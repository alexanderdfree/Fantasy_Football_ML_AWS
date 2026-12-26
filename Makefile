# Fantasy Football ML — shared local, CI, and AI-review DevOps entrypoint.
UV ?= uv
UNIT_TESTS ?=
UNIT_TEST_ARGS = $(foreach test,$(UNIT_TESTS),--tests "$(test)")
UNIT_JOBS ?= auto
ACTIONLINT ?= $(shell command -v actionlint 2>/dev/null)
SHELL_SCRIPTS := $(shell git ls-files '*.sh')
DOCKERFILES := Dockerfile src/batch/Dockerfile.train src/batch/Dockerfile.runtime infra/maintenance/Dockerfile
LINT_JOBS ?= $(or $(shell getconf _NPROCESSORS_ONLN 2>/dev/null),4)
LINT_TARGETS := \
	lint-ruff-check \
	lint-ruff-format \
	lint-manifests \
	lint-deptry \
	lint-vulture \
	lint-shellcheck \
	lint-hadolint \
	lint-zizmor \
	lint-templates \
	lint-cfn \
	lint-actionlint
LINT_MAKE_FLAGS = --no-print-directory $(if $(findstring j,$(filter -%,$(filter-out --% -I%,$(MFLAGS)))),,-j$(LINT_JOBS)) $(if $(filter -O% --output-sync%,$(MFLAGS)),,$(if $(filter output-sync,$(.FEATURES)),--output-sync=target,))
.DEFAULT_GOAL := sync

.PHONY: sync lock lint $(LINT_TARGETS) docs typecheck image-package-check infra-unit infra-check unit check

sync:
	$(UV) sync --locked --group dev

lock:
	$(UV) lock --check

lint:
	@$(MAKE) $(LINT_MAKE_FLAGS) $(LINT_TARGETS)

lint-ruff-check:
	$(UV) run --no-sync ruff check .

lint-ruff-format:
	$(UV) run --no-sync ruff format --check .

lint-manifests:
	$(UV) run --no-sync python -m src.packaging.dependencies --check

lint-deptry:
	$(UV) run --no-sync deptry .

lint-vulture:
	$(UV) run --no-sync vulture

lint-shellcheck:
	$(UV) run --no-sync shellcheck -x $(SHELL_SCRIPTS)

lint-hadolint:
	$(UV) run --no-sync hadolint $(DOCKERFILES)

lint-zizmor:
	$(UV) run --no-sync zizmor --offline --config .github/zizmor.yml .github/workflows

lint-templates:
	$(UV) run --no-sync python infra/foundation/templates.py --check

lint-cfn: lint-templates
	$(UV) run --no-sync cfn-lint -t infra/maintenance/template.yaml infra/.local/templates/access.json infra/.local/templates/foundation.json

# actionlint 1.7.12 lags behind GitHub Actions' concurrency.queue: max syntax.
ACTIONLINT_FLAGS ?= -ignore 'unexpected key "queue" for "concurrency" section'

lint-actionlint:
	$(if $(ACTIONLINT),"$(ACTIONLINT)" $(ACTIONLINT_FLAGS),$(if $(filter true,$(CI)),@echo "actionlint is required in CI" >&2; exit 1,@:))

docs:
	$(UV) run --no-sync python scripts/maintenance/check_docs.py

typecheck:
	$(UV) run --no-sync ty check

image-package-check:
	$(UV) run --no-sync python scripts/maintenance/check_image_package.py --uv "$(UV)"

infra-unit:
	PYTHONPATH=. $(UV) run --no-sync pytest --confcutdir=tests/infrastructure -o addopts=--strict-markers -m unit tests/infrastructure

infra-check: lint-cfn infra-unit

unit:
	$(UV) run --no-sync python scripts/validation/unit_tests.py --suite unit --jobs "$(UNIT_JOBS)" $(UNIT_TEST_ARGS)

check:
	@$(MAKE) $(LINT_MAKE_FLAGS) lock $(LINT_TARGETS) docs typecheck image-package-check
	$(MAKE) unit
