#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || "$1" = -* ]]; then
    printf 'Usage: bash %s <root@host-or-ssh-alias>\n' "$0" >&2
    exit 2
fi

ssh_target=$1
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
site_template="$project_dir/configs/herbid-aliyun.Caddyfile"

{
    printf 'site_template=%q\n' "$(<"$site_template")"
    cat <<'REMOTE'
set -euo pipefail
umask 077

config=/etc/caddy/Caddyfile
host=herbid.lightking.com.cn

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

[[ $(id -u) == 0 ]] || fail 'Run this deployment with an authorized root SSH login.'
[[ -f "$config" && ! -L "$config" ]] || fail 'Expected a regular /etc/caddy/Caddyfile; no deployment made.'
systemctl is-active --quiet caddy || fail 'The caddy systemd service is inactive; no deployment made.'
for setting in ExecStart ExecReload; do
    service_command=$(systemctl show caddy --property="$setting" --value)
    [[ "$service_command" == *"--config $config"* ]] || fail "Caddy $setting uses a different config; no deployment made."
done

exec 9>/run/lock/herbid-caddy.lock
flock -n 9 || fail 'Another HerbID deployment is running.'

relay_addresses=$(ss -H -ltn 'sport = :18080' | awk '{print $4}')
[[ "$relay_addresses" == 127.0.0.1:18080 ]] || fail 'Start the SSH relay first. Port 18080 must listen only on 127.0.0.1.'
relay_health=$(curl --noproxy '*' -fsS --max-time 8 http://127.0.0.1:18080/v1/health) \
    || fail 'The VPS could not reach the recognition service through the relay.'
printf '%s\n' "$relay_health" | python3 -c 'import json, sys; sys.exit(0 if json.load(sys.stdin).get("vlm_enabled") is False else 1)' \
    || fail 'The visitor backend must report vlm_enabled=false before publishing without a password.'

workdir=$(mktemp -d)
candidate=''
backup=''
keep_backup=false
cleanup() {
    if [[ -n "$candidate" ]]; then rm -f -- "$candidate"; fi
    if [[ -n "$backup" && "$keep_backup" != true ]]; then rm -f -- "$backup"; fi
    rm -f -- "$workdir/running.json" "$workdir/existing.json"
    rmdir -- "$workdir"
}
trap cleanup EXIT

curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:2019/config/ > "$workdir/running.json" \
    || fail 'The local Caddy admin API is unavailable; no deployment made.'
backup=$(mktemp /etc/caddy/.Caddyfile-before-herbid.XXXXXX)
cp -p -- "$config" "$backup"
caddy adapt --config "$backup" --adapter caddyfile > "$workdir/existing.json"
candidate=$(mktemp /etc/caddy/.Caddyfile-herbid.XXXXXX)
cp -p -- "$backup" "$candidate"
python3 - "$workdir" "$host" "$candidate" "$site_template" <<'PY'
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
running = json.loads((root / "running.json").read_text())
existing = json.loads((root / "existing.json").read_text())
if running != existing:
    sys.exit("Caddy's running config differs from its file; no deployment made.")

host, candidate_path, site_template = sys.argv[2:]
candidate = Path(candidate_path)
text = candidate.read_text()
servers = existing.get("apps", {}).get("http", {}).get("servers", {})
routes = [
    route for server in servers.values() for route in server.get("routes", [])
    if any(host in condition.get("host", []) for condition in route.get("match", []))
]

if not routes:
    candidate.write_text(f"{text}\n{site_template}\n")
    sys.exit(0)

site_header = list(re.finditer(rf"(?m)^{re.escape(host)}[ \t]+\{{[ \t]*$", text))
if len(routes) != 1 or len(site_header) != 1:
    sys.exit("HerbID uses a different site layout; no deployment made.")

auth = re.compile(
    r"\n[ \t]+(?:basic_auth|basicauth)[ \t]+\{[ \t]*\n"
    r"[ \t]+herbid[ \t]+\$2[aby]\$[0-9]{2}\$[a-zA-Z0-9./]{53}[ \t]*\n"
    r"[ \t]+\}[ \t]*\n"
)
start = site_header[0].end()
password_block = auth.match(text, start)
if password_block is None:
    route_json = json.dumps(routes[0])
    if '"authentication"' not in route_json and '"127.0.0.1:18080"' in route_json:
        sys.exit(0)
    sys.exit("HerbID authentication does not match the expected configuration; no deployment made.")

candidate.write_text(text[:start] + "\n" + text[password_block.end():])
PY

if cmp -s "$backup" "$candidate"; then
    printf 'Caddy configuration already allows password-free access to %s.\n' "$host"
    exit 0
fi
caddy validate --config "$candidate" --adapter caddyfile
cmp -s "$config" "$backup" || fail 'The Caddyfile changed during preparation; no deployment made.'
mv -- "$candidate" "$config"
candidate=''
keep_backup=true

if ! systemctl reload caddy; then
    cp -p -- "$backup" "$config"
    systemctl reload caddy || fail "Original Caddyfile restored, but reload failed. Backup: $backup"
    fail "HerbID reload failed. The original Caddyfile was restored. Backup: $backup"
fi

printf 'Caddy configuration loaded for %s. Backup: %s\n' "$host" "$backup"
REMOTE
} | ssh -T -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -- "$ssh_target" 'bash -s'
