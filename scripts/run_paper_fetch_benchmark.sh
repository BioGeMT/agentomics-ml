#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

image="agentomics:dev"
python="/opt/conda/envs/agentomics-env/bin/python"
query_file="scripts/paper_fetch_queries.toml"

container_path() {
    local host_path="$1"
    case "$host_path" in
        "$repo_root"/*) printf '/repository/%s\n' "${host_path#"$repo_root"/}" ;;
        *)
            printf 'Output path must be inside the repository: %s\n' "$host_path" >&2
            return 1
            ;;
    esac
}

run_python() {
    local proxy_args=()
    local variable_name
    for variable_name in HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy; do
        if [[ -n "${!variable_name:-}" ]]; then
            proxy_args+=(--env "$variable_name")
        fi
    done
    docker run --rm --user "$(id -u):$(id -g)" \
        -v "$repo_root:/repository" -w /repository -e PYTHONPATH=/repository/src \
        "${proxy_args[@]}" \
        -e ASTA_API_KEY -e S2_API_KEY -e UNPAYWALL_EMAIL \
        --entrypoint "$python" "$image" "$@"
}

validate_smoke_results() {
    local smoke_path="$1"
    run_python -c '
import csv
import json
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "results.csv"
with path.open(newline="", encoding="utf-8") as source:
    rows = list(csv.DictReader(source))
expected = {
    "asta_top10",
    "asta_top30",
    "asta_top30_openaire_recovery",
    "openaire_top30",
}
if len(rows) != len(expected) or {row["variant"] for row in rows} != expected:
    raise SystemExit(f"Smoke output is incomplete: {path}")
errors = []
for row in rows:
    failures = json.loads(row["failure_reasons"] or "{}")
    has_variant_error = any(reason.startswith("variant_error:") for reason in failures)
    search_timed_out = row["candidate_count"] == "0" and "time_budget" in failures
    if has_variant_error or search_timed_out:
        detail = row.get("error_detail", "")
        errors.append("{}: {}; {}".format(row["variant"], failures, detail))
if errors:
    raise SystemExit("Smoke run had variant errors: " + "; ".join(errors))
' "$smoke_path"
}

check_run_requirements() {
    command -v docker >/dev/null || {
        printf 'Docker is required.\n' >&2
        return 1
    }
    docker image inspect "$image" >/dev/null 2>&1 || {
        printf 'Docker image %s is unavailable.\n' "$image" >&2
        return 1
    }
    [[ -f "$query_file" ]] || {
        printf 'Query file is missing: %s\n' "$query_file" >&2
        return 1
    }
    prompt_for_credential ASTA_API_KEY
    prompt_for_credential S2_API_KEY
    prompt_for_credential UNPAYWALL_EMAIL
}

prompt_for_credential() {
    local variable_name="$1"
    local value
    if [[ -z "${!variable_name:-}" ]]; then
        [[ -t 0 ]] || {
            printf 'Set %s in the environment when running non-interactively.\n' "$variable_name" >&2
            return 1
        }
        read -r -s -p "Paste ${variable_name}: " value || return 1
        printf '\n' >&2
        [[ -n "$value" ]] || {
            printf '%s cannot be empty.\n' "$variable_name" >&2
            return 1
        }
        printf -v "$variable_name" '%s' "$value"
    fi
    export "$variable_name"
}

run_benchmark() {
    local output_root="$1"
    local request_timeout="$2"
    mkdir -p "$output_root"
    output_root="$(cd "$output_root" && pwd)"
    local output_path
    output_path="$(container_path "$output_root")"
    if [[ -n "$(find "$output_root" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        printf 'Output directory must be empty: %s\n' "$output_root" >&2
        return 1
    fi

    check_run_requirements
    run_python -m scripts.benchmark_paper_fetch \
        --queries "$query_file" \
        --timeout "$request_timeout" \
        --query-id general_mirna_graph_models \
        --output "$output_path/smoke"
    validate_smoke_results "$output_path/smoke"

    run_python -m scripts.benchmark_paper_fetch \
        --queries "$query_file" \
        --timeout "$request_timeout" \
        --repeats 2 \
        --output "$output_path/full"

    printf 'Full results: %s/full\n' "$output_root"
    printf 'Label relevance in %s/full/judgments.csv, then run report mode on that directory.\n' "$output_root"
}

write_report() {
    local results_dir="$1"
    [[ -d "$results_dir" ]] || {
        printf 'Results directory is missing: %s\n' "$results_dir" >&2
        return 1
    }
    results_dir="$(cd "$results_dir" && pwd)"
    local results_path
    results_path="$(container_path "$results_dir")"
    docker run --rm --user "$(id -u):$(id -g)" \
        -v "$repo_root:/repository" -w /repository -e PYTHONPATH=/repository/src \
        --entrypoint "$python" "$image" \
        -m scripts.benchmark_paper_fetch --report-only "$results_path"
    printf 'Updated report: %s/summary.md\n' "$results_dir"
}

run_mode() {
    shift
    local output_root=""
    local request_timeout=120
    while (($#)); do
        case "$1" in
            --asta-api-key)
                [[ "$#" -ge 2 && -n "$2" ]] || { printf 'Expected a value after --asta-api-key\n' >&2; return 2; }
                ASTA_API_KEY="$2"
                shift 2
                ;;
            --s2-api-key)
                [[ "$#" -ge 2 && -n "$2" ]] || { printf 'Expected a value after --s2-api-key\n' >&2; return 2; }
                S2_API_KEY="$2"
                shift 2
                ;;
            --unpaywall-email)
                [[ "$#" -ge 2 && -n "$2" ]] || { printf 'Expected a value after --unpaywall-email\n' >&2; return 2; }
                UNPAYWALL_EMAIL="$2"
                shift 2
                ;;
            --output-root)
                [[ "$#" -ge 2 && -n "$2" ]] || { printf 'Expected a value after --output-root\n' >&2; return 2; }
                output_root="$2"
                shift 2
                ;;
            --timeout)
                [[ "$#" -ge 2 && -n "$2" ]] || { printf 'Expected a value after --timeout\n' >&2; return 2; }
                request_timeout="$2"
                shift 2
                ;;
            *)
                printf 'Unknown run option: %s\n' "$1" >&2
                return 2
                ;;
        esac
    done
    default_output="outputs/paper-fetch-$(date -u +%Y%m%dT%H%M%SZ)"
    run_benchmark "${output_root:-$default_output}" "$request_timeout"
}

case "${1:-}" in
    run)
        run_mode "$@"
        ;;
    report)
        [[ "$#" -eq 2 ]] || { printf 'Expected: report OUTPUT_DIR\n' >&2; exit 2; }
        write_report "$2"
        ;;
    *)
        printf 'Expected mode: run or report\n' >&2
        exit 2
        ;;
esac
