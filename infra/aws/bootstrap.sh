#!/usr/bin/env bash
# Stand up the full ECS/ALB/ACM stack for the serving application domain.
# Reconciles roles and resources; reruns register a task definition and deploy it.
#
# Prereqs (run before this script):
#   1. Project Python environment installed (PYTHON may select its interpreter).
#   2. Export S3_BUCKET naming the bucket with approved manifests for all 6 positions (training or seeding).
#   3. One seed ARM64 image pushed to ECR:
#        aws ecr get-login-password --region us-east-1 \
#          | docker login --username AWS --password-stdin \
#              "$ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com"
#        docker buildx build --platform linux/arm64 \
#          -t "$ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/fantasy-predictor:bootstrap" \
#          --push .
#
# Outputs: infra/aws/.env.out with resource IDs; final line prints ALB DNS.
# Run from the repo root:  bash infra/aws/bootstrap.sh

set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
ECR_REPO="fantasy-predictor"
CLUSTER="fantasy-cluster"
SERVICE="fantasy-service"
TASK_FAMILY="fantasy-predictor"
LOG_GROUP="/ecs/fantasy-predictor"
EXEC_ROLE="ecsTaskExecutionRole"
TASK_ROLE="fantasyTaskRole"
ALB_NAME="fantasy-alb"
TG_NAME="fantasy-tg"
ALB_SG_NAME="fantasy-alb-sg"
ECS_SG_NAME="fantasy-ecs-sg"
DOMAIN="${DOMAIN:-fantasy.example.com}"
DNS_ZONE="${DNS_ZONE:-example.com}"
IMAGE_TAG="${IMAGE_TAG:-bootstrap}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=infra/artifact-bucket.sh
source "$SCRIPT_DIR/../artifact-bucket.sh"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="${PYTHON:-python}"
OUT_FILE="$SCRIPT_DIR/.env.out"

log() { echo "[bootstrap] $*"; }
out() { echo "$1=$2" >> "$OUT_FILE"; }

# Verify the production consumer and load/predict path before any AWS mutation.
# Loose legacy mirrors do not prove the configured image can boot.
log "Checking approved manifest-backed models for all 6 positions..."
(
  cd "$REPO_ROOT"
  "$PYTHON" -m src.scripts.seed_s3_models --verify-only --bucket "$S3_BUCKET" --region "$REGION"
  # Artifact-only workers require a complete serving generation, not just
  # weights. Build it with src.prediction.build_snapshot before bootstrapping.
  AWS_REGION="$REGION" "$PYTHON" -m src.artifacts.serving_snapshot wait \
    --bucket "$S3_BUCKET" --prefix models --timeout 0
)
# Bootstrap registers the template directly. Normal deployments get the same
# owner/repo from github.repository in deploy.yml.
BENCHMARK_REPO_SLUG="${BENCHMARK_REPO_SLUG:-${GITHUB_REPOSITORY:-}}"
if [[ -z "$BENCHMARK_REPO_SLUG" ]]; then
  origin=$(git -C "$REPO_ROOT" remote get-url origin 2>/dev/null || true)
  if [[ "$origin" =~ ^(https://github\.com/|git@github\.com:|ssh://git@github\.com/)([^/]+/[^/]+)/?$ ]]; then
    BENCHMARK_REPO_SLUG="${BASH_REMATCH[2]%.git}"
  fi
fi
if [[ ! "$BENCHMARK_REPO_SLUG" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]]; then
  log "Set BENCHMARK_REPO_SLUG to the GitHub owner/repository for dashboard links."
  exit 1
fi
: > "$OUT_FILE"

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
log "Account $ACCOUNT_ID in $REGION"
out ACCOUNT_ID "$ACCOUNT_ID"

# ---------------------------------------------------------------------------
# Step 1: ECR repo + verify seed image exists
# ---------------------------------------------------------------------------
if ! aws ecr describe-repositories --repository-names "$ECR_REPO" --region "$REGION" >/dev/null 2>&1; then
  log "Creating ECR repo $ECR_REPO..."
  aws ecr create-repository --repository-name "$ECR_REPO" --region "$REGION" >/dev/null
fi
ECR_URI="$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/$ECR_REPO"
out ECR_URI "$ECR_URI"

if ! aws ecr describe-images --repository-name "$ECR_REPO" --image-ids imageTag="$IMAGE_TAG" --region "$REGION" >/dev/null 2>&1; then
  log "ERROR: no $ECR_URI:$IMAGE_TAG image found. Push the seed image first (see header)."
  exit 1
fi
log "ECR seed image verified: $ECR_URI:$IMAGE_TAG"

# ---------------------------------------------------------------------------
# Step 2: IAM roles
# ---------------------------------------------------------------------------
if ! aws iam get-role --role-name "$EXEC_ROLE" >/dev/null 2>&1; then
  log "Creating $EXEC_ROLE..."
  aws iam create-role \
    --role-name "$EXEC_ROLE" \
    --assume-role-policy-document "file://$SCRIPT_DIR/task-trust-policy.json" >/dev/null
  aws iam attach-role-policy \
    --role-name "$EXEC_ROLE" \
    --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy
fi
EXEC_ROLE_ARN="arn:aws:iam::$ACCOUNT_ID:role/$EXEC_ROLE"
out EXEC_ROLE_ARN "$EXEC_ROLE_ARN"

if ! aws iam get-role --role-name "$TASK_ROLE" >/dev/null 2>&1; then
  log "Creating $TASK_ROLE (S3 read for models)..."
  aws iam create-role \
    --role-name "$TASK_ROLE" \
    --assume-role-policy-document "file://$SCRIPT_DIR/task-trust-policy.json" >/dev/null
fi
put_artifact_policy "$SCRIPT_DIR/task-role-policy.json" "$TASK_ROLE" "fantasy-s3-read"
TASK_ROLE_ARN="arn:aws:iam::$ACCOUNT_ID:role/$TASK_ROLE"
out TASK_ROLE_ARN "$TASK_ROLE_ARN"

# ---------------------------------------------------------------------------
# Step 3: CloudWatch log group
# ---------------------------------------------------------------------------
EXISTING_LOG_GROUPS="$(aws logs describe-log-groups --log-group-name-prefix "$LOG_GROUP" --region "$REGION" \
  --query 'logGroups[?logGroupName==`'"$LOG_GROUP"'`]' --output text)"
if ! grep -q "$LOG_GROUP" <<< "$EXISTING_LOG_GROUPS"; then
  log "Creating log group $LOG_GROUP..."
  aws logs create-log-group --log-group-name "$LOG_GROUP" --region "$REGION"
  aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days 14 --region "$REGION"
fi

# ---------------------------------------------------------------------------
# Step 4: ECS cluster
# ---------------------------------------------------------------------------
STATUS=$(aws ecs describe-clusters --clusters "$CLUSTER" --region "$REGION" \
  --query 'clusters[0].status' --output text 2>/dev/null || echo NONE)
if [ "$STATUS" != "ACTIVE" ]; then
  log "Creating ECS cluster $CLUSTER..."
  aws ecs create-cluster --cluster-name "$CLUSTER" --region "$REGION" >/dev/null
fi

# ---------------------------------------------------------------------------
# Step 5: VPC / subnets / security groups
# ---------------------------------------------------------------------------
VPC_ID=$(aws ec2 describe-vpcs --filters "Name=isDefault,Values=true" \
  --query 'Vpcs[0].VpcId' --output text --region "$REGION")
if [ "$VPC_ID" = "None" ] || [ -z "$VPC_ID" ]; then
  log "ERROR: no default VPC in $REGION. Create one or edit this script to target a specific VPC."
  exit 1
fi
out VPC_ID "$VPC_ID"

# Pick 2 public subnets in different AZs.
SUBNET_IDS=$(aws ec2 describe-subnets --region "$REGION" \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=map-public-ip-on-launch,Values=true" \
  --query 'Subnets[].[SubnetId,AvailabilityZone]' --output text \
  | sort -u -k2,2 | head -2 | awk '{print $1}' | paste -sd, -)
if [ "$(echo "$SUBNET_IDS" | tr ',' '\n' | wc -l)" -lt 2 ]; then
  log "ERROR: need at least 2 public subnets in different AZs in VPC $VPC_ID."
  exit 1
fi
out SUBNET_IDS "$SUBNET_IDS"
log "Using subnets: $SUBNET_IDS"

ALB_SG_ID=$(aws ec2 describe-security-groups --region "$REGION" \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=group-name,Values=$ALB_SG_NAME" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || echo None)
if [ "$ALB_SG_ID" = "None" ] || [ -z "$ALB_SG_ID" ]; then
  log "Creating SG $ALB_SG_NAME..."
  ALB_SG_ID=$(aws ec2 create-security-group --region "$REGION" \
    --group-name "$ALB_SG_NAME" --vpc-id "$VPC_ID" \
    --description "ALB ingress 80/443" --query GroupId --output text)
  aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$ALB_SG_ID" \
    --protocol tcp --port 80  --cidr 0.0.0.0/0 >/dev/null
  aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$ALB_SG_ID" \
    --protocol tcp --port 443 --cidr 0.0.0.0/0 >/dev/null
fi
out ALB_SG_ID "$ALB_SG_ID"

ECS_SG_ID=$(aws ec2 describe-security-groups --region "$REGION" \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=group-name,Values=$ECS_SG_NAME" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || echo None)
if [ "$ECS_SG_ID" = "None" ] || [ -z "$ECS_SG_ID" ]; then
  log "Creating SG $ECS_SG_NAME..."
  ECS_SG_ID=$(aws ec2 create-security-group --region "$REGION" \
    --group-name "$ECS_SG_NAME" --vpc-id "$VPC_ID" \
    --description "ECS tasks, :8000 from ALB SG only" --query GroupId --output text)
  aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$ECS_SG_ID" \
    --protocol tcp --port 8000 --source-group "$ALB_SG_ID" >/dev/null
fi
out ECS_SG_ID "$ECS_SG_ID"

# ---------------------------------------------------------------------------
# Step 6: ALB + target group
# ---------------------------------------------------------------------------
ALB_ARN=$(aws elbv2 describe-load-balancers --region "$REGION" \
  --names "$ALB_NAME" --query 'LoadBalancers[0].LoadBalancerArn' --output text 2>/dev/null || echo None)
if [ "$ALB_ARN" = "None" ] || [ -z "$ALB_ARN" ]; then
  log "Creating ALB $ALB_NAME..."
  IFS=',' read -r -a ALB_SUBNET_ARRAY <<< "$SUBNET_IDS"
  ALB_ARN=$(aws elbv2 create-load-balancer --region "$REGION" \
    --name "$ALB_NAME" --type application --scheme internet-facing \
    --security-groups "$ALB_SG_ID" \
    --subnets "${ALB_SUBNET_ARRAY[@]}" \
    --query 'LoadBalancers[0].LoadBalancerArn' --output text)
fi
ALB_DNS=$(aws elbv2 describe-load-balancers --region "$REGION" \
  --load-balancer-arns "$ALB_ARN" --query 'LoadBalancers[0].DNSName' --output text)
out ALB_ARN "$ALB_ARN"
out ALB_DNS "$ALB_DNS"
log "ALB: $ALB_DNS"

TG_ARN=$(aws elbv2 describe-target-groups --region "$REGION" \
  --names "$TG_NAME" --query 'TargetGroups[0].TargetGroupArn' --output text 2>/dev/null || echo None)
if [ "$TG_ARN" = "None" ] || [ -z "$TG_ARN" ]; then
  log "Creating target group $TG_NAME..."
  TG_ARN=$(aws elbv2 create-target-group --region "$REGION" \
    --name "$TG_NAME" --protocol HTTP --port 8000 \
    --vpc-id "$VPC_ID" --target-type ip \
    --health-check-path /ready --matcher HttpCode=200 --health-check-interval-seconds 30 \
    --health-check-timeout-seconds 5 --healthy-threshold-count 2 --unhealthy-threshold-count 3 \
    --query 'TargetGroups[0].TargetGroupArn' --output text)
fi
out TG_ARN "$TG_ARN"

# ---------------------------------------------------------------------------
# Step 7: ACM cert for the application subdomain — DNS validation
# ---------------------------------------------------------------------------
CERT_ARN=$(aws acm list-certificates --region "$REGION" \
  --query "CertificateSummaryList[?DomainName==\`$DOMAIN\`].CertificateArn | [0]" --output text)
if [ "$CERT_ARN" = "None" ] || [ -z "$CERT_ARN" ]; then
  log "Requesting ACM cert for $DOMAIN..."
  CERT_ARN=$(aws acm request-certificate --region "$REGION" \
    --domain-name "$DOMAIN" \
    --validation-method DNS \
    --query CertificateArn --output text)
  sleep 5
fi
out CERT_ARN "$CERT_ARN"

log "Fetching ACM DNS validation records..."
for i in $(seq 1 30); do
  RECORDS=$(aws acm describe-certificate --region "$REGION" --certificate-arn "$CERT_ARN" \
    --query 'Certificate.DomainValidationOptions[].ResourceRecord' --output json)
  if [ "$(echo "$RECORDS" | jq 'length')" -gt 0 ] \
     && [ "$(echo "$RECORDS" | jq '[.[] | select(.Name != null)] | length')" -gt 0 ]; then
    break
  fi
  sleep 5
done

echo ""
echo "======================================================================"
echo "ACM requires DNS validation. Add these records in Namecheap"
echo "(Domain List -> $DNS_ZONE -> Manage -> Advanced DNS). For each CNAME,"
echo "Namecheap auto-appends \".$DNS_ZONE\" — paste the short host shown below."
echo "----------------------------------------------------------------------"
echo "$RECORDS" | jq -r --arg zone "$DNS_ZONE" \
  '.[] | "  Host:  \(.Name | rtrimstr(".") | rtrimstr("." + $zone))\n  Value: \(.Value)\n  Type:  \(.Type)\n"'
echo "======================================================================"
read -r -p "Press ENTER once the records are in Namecheap... "

log "Polling ACM for ISSUED status (up to 40 min)..."
for i in $(seq 1 80); do
  STATUS=$(aws acm describe-certificate --region "$REGION" --certificate-arn "$CERT_ARN" \
    --query Certificate.Status --output text)
  log "ACM status: $STATUS (attempt $i/80)"
  if [ "$STATUS" = "ISSUED" ]; then break; fi
  if [ "$STATUS" = "FAILED" ]; then log "ERROR: ACM validation failed."; exit 1; fi
  sleep 30
done
[ "$STATUS" = "ISSUED" ] || { log "ERROR: ACM not ISSUED after polling."; exit 1; }

# ---------------------------------------------------------------------------
# Step 8: Listeners (443 HTTPS -> TG, 80 -> redirect 443)
# ---------------------------------------------------------------------------
HTTPS_ARN=$(aws elbv2 describe-listeners --region "$REGION" --load-balancer-arn "$ALB_ARN" \
  --query "Listeners[?Port==\`443\`].ListenerArn | [0]" --output text 2>/dev/null || echo None)
if [ "$HTTPS_ARN" = "None" ] || [ -z "$HTTPS_ARN" ]; then
  log "Creating HTTPS listener..."
  aws elbv2 create-listener --region "$REGION" --load-balancer-arn "$ALB_ARN" \
    --protocol HTTPS --port 443 \
    --certificates "CertificateArn=$CERT_ARN" \
    --ssl-policy ELBSecurityPolicy-TLS13-1-2-2021-06 \
    --default-actions "Type=forward,TargetGroupArn=$TG_ARN" >/dev/null
else
  log "Updating HTTPS listener certificate for $DOMAIN..."
  aws elbv2 modify-listener --region "$REGION" --listener-arn "$HTTPS_ARN" \
    --certificates "CertificateArn=$CERT_ARN" >/dev/null
fi

HTTP_ARN=$(aws elbv2 describe-listeners --region "$REGION" --load-balancer-arn "$ALB_ARN" \
  --query "Listeners[?Port==\`80\`].ListenerArn | [0]" --output text 2>/dev/null || echo None)
if [ "$HTTP_ARN" = "None" ] || [ -z "$HTTP_ARN" ]; then
  log "Creating HTTP->HTTPS redirect listener..."
  aws elbv2 create-listener --region "$REGION" --load-balancer-arn "$ALB_ARN" \
    --protocol HTTP --port 80 \
    --default-actions 'Type=redirect,RedirectConfig={Protocol=HTTPS,Port=443,StatusCode=HTTP_301}' >/dev/null
fi

# ---------------------------------------------------------------------------
# Step 9: Task definition
# ---------------------------------------------------------------------------
TASK_BUCKET_VALUE="$S3_BUCKET"
log "All 6 approved model artifacts passed the initial consumer preflight."

TASK_DEF_JSON=$(sed \
  -e "s|__ACCOUNT_ID__|$ACCOUNT_ID|g" \
  -e "s|__REGION__|$REGION|g" \
  -e "s|__ECR_URI__|$ECR_URI|g" \
  -e "s|__IMAGE_TAG__|$IMAGE_TAG|g" \
  -e "s|__BENCHMARK_REPO_SLUG__|$BENCHMARK_REPO_SLUG|g" \
  -e "s|__FF_MODEL_S3_BUCKET__|$TASK_BUCKET_VALUE|g" \
  "$SCRIPT_DIR/task-definition.json")
TASK_DEF_FILE="$(mktemp)"
echo "$TASK_DEF_JSON" > "$TASK_DEF_FILE"
log "Registering task definition $TASK_FAMILY..."
TASK_DEF_ARN=$(aws ecs register-task-definition --region "$REGION" \
  --cli-input-json "file://$TASK_DEF_FILE" \
  --query 'taskDefinition.taskDefinitionArn' --output text)
rm -f "$TASK_DEF_FILE"
out TASK_DEF_ARN "$TASK_DEF_ARN"

# ---------------------------------------------------------------------------
# Step 10: ECS service
# ---------------------------------------------------------------------------
SVC_STATUS=$(aws ecs describe-services --cluster "$CLUSTER" --services "$SERVICE" --region "$REGION" \
  --query 'services[0].status' --output text 2>/dev/null || echo MISSING)
if [ "$SVC_STATUS" = "ACTIVE" ]; then
  log "Service exists — updating to new task def + forcing new deployment..."
  aws ecs update-service --region "$REGION" \
    --cluster "$CLUSTER" --service "$SERVICE" \
    --task-definition "$TASK_DEF_ARN" --force-new-deployment >/dev/null
else
  log "Creating ECS service $SERVICE..."
  aws ecs create-service --region "$REGION" \
    --cluster "$CLUSTER" --service-name "$SERVICE" \
    --task-definition "$TASK_DEF_ARN" \
    --desired-count 1 --launch-type FARGATE \
    --network-configuration "awsvpcConfiguration={subnets=[$(echo "$SUBNET_IDS" | tr ',' ' ' | sed 's/ /,/g')],securityGroups=[$ECS_SG_ID],assignPublicIp=ENABLED}" \
    --load-balancers "targetGroupArn=$TG_ARN,containerName=fantasy-predictor,containerPort=8000" \
    --health-check-grace-period-seconds 120 \
    --availability-zone-rebalancing DISABLED >/dev/null
fi

log "Waiting for service to stabilize (can take 3-5 min)..."
aws ecs wait services-stable --cluster "$CLUSTER" --services "$SERVICE" --region "$REGION"

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "======================================================================"
echo "DONE. Resource IDs saved to $OUT_FILE"
echo "----------------------------------------------------------------------"
echo "ALB DNS:   $ALB_DNS"
echo ""
echo "Next: add this record in Namecheap Advanced DNS for $DNS_ZONE:"
echo "  CNAME  ${DOMAIN%."$DNS_ZONE"}  -> $ALB_DNS"
echo ""
echo "Smoke test (works now without DNS, will warn on cert):"
echo "  curl -I http://$ALB_DNS/health"
echo "======================================================================"
