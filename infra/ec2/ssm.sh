#!/usr/bin/env bash
# Shared SSM lifecycle for the warm trainer and its manual diagnostics.
set -euo pipefail
instance=${EC2_TRAINER_INSTANCE_ID:?set EC2_TRAINER_INSTANCE_ID to the warm trainer}

send_command() {
  aws ssm send-command --targets "Key=InstanceIds,Values=$instance" \
    --document-name AWS-RunShellScript --region "$AWS_REGION" \
    --query Command.CommandId --output text "$@"
}

invocation() {
  aws ssm get-command-invocation --instance-id "$instance" \
    --command-id "$1" --region "$AWS_REGION" --query "$2" --output "$3"
}

case "$1" in
  start)
    aws ec2 start-instances --instance-ids "$instance" --region "$AWS_REGION" >/dev/null
    aws ec2 wait instance-running --instance-ids "$instance" --region "$AWS_REGION"
    for i in {1..30}; do
      status=$(aws ssm describe-instance-information --region "$AWS_REGION" \
        --filters "Key=InstanceIds,Values=$instance" \
        --query 'InstanceInformationList[0].PingStatus' --output text || echo None)
      if [ "$status" = Online ]; then exit 0; fi
      echo "SSM status $status (attempt $i/30)"
      sleep 10
    done
    echo "Timed out waiting for SSM" >&2
    exit 1
    ;;
  bootstrap)
    # Verify the host breadcrumb, or install the checked-in ff-train wrapper.
    params='commands=["test -f /opt/ff/config/bootstrap-complete && cat /opt/ff/config/bootstrap-complete"]'
    if [ -n "${2:-}" ]; then params="file://$2"; fi
    id=$(send_command --parameters "$params")
    aws ssm wait command-executed --command-id "$id" --instance-id "$instance" --region "$AWS_REGION"
    invocation "$id" StandardOutputContent text
    ;;
  submit)
    timeout=$(jq -er '.executionTimeout[0] | select(test("^[0-9]+$"))' "$3")
    echo "timeout=$timeout" >> "$GITHUB_OUTPUT"
    id=$(send_command --comment "$2" --parameters "file://$3" \
      --cloud-watch-output-config "CloudWatchLogGroupName=/ff/training,CloudWatchOutputEnabled=true")
    echo "SSM command $id"
    echo "command_id=$id" >> "$GITHUB_OUTPUT"
    ;;
  wait)
    # The built-in command-executed waiter stops after ~100s.
    deadline=$((SECONDS + $3))
    while (( SECONDS < deadline )); do
      status=$(invocation "$2" Status text)
      echo "SSM command $2 status $status"
      case "$status" in
        Success) exit 0 ;;
        Pending|InProgress|Delayed) sleep "$4" ;;
        *) exit 1 ;;
      esac
    done
    echo "SSM command $2 timed out after $3 seconds" >&2
    exit 1
    ;;
  cancel)
    # Release the trainer flock on cancellation or a local wait timeout.
    aws ssm cancel-command --command-id "$2" --instance-ids "$instance" --region "$AWS_REGION" || true
    ;;
  logs)
    if [ -z "${3:-}" ]; then
      invocation "$2" '{Status:Status,StdOut:StandardOutputContent,StdErr:StandardErrorContent}' json
    else
      output=$(invocation "$2" StandardOutputContent text)
      echo "$output"
      {
        echo "## $3"
        echo '```'
        tail -n "$4" <<< "$output"
        echo '```'
        echo 'Full log in CloudWatch /ff/training (SSM truncates output at ~24KB).'
      } >> "$GITHUB_STEP_SUMMARY"
    fi
    ;;
  *) echo "Unknown SSM operation $1" >&2; exit 1 ;;
esac
