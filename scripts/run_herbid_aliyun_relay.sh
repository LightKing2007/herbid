#!/usr/bin/env bash
set -euo pipefail

mode=relay
case ${1:-} in
    --check) mode=check; shift ;;
    --guarded) mode=guarded; shift ;;
esac

if [[ $# -ne 1 || "$1" = -* ]]; then
    printf 'Usage: bash %s [--check|--guarded] <ssh-alias-or-user@host>\n' "$0" >&2
    exit 2
fi

ssh_target=$1
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
caddy_config="$project_dir/configs/herbid-loopback.Caddyfile"

if [[ "$mode" = check ]]; then
    printf 'DNS for herbid.lightking.com.cn from this network:\n'
    dig +short +time=2 +tries=1 herbid.lightking.com.cn A || true
    dig +short +time=2 +tries=1 herbid.lightking.com.cn AAAA || true

    printf '\nLocal recognition health:\n'
    curl --noproxy '*' -sS --max-time 5 -o /dev/null -w 'HTTP %{http_code}\n' \
        http://127.0.0.1:8000/v1/health || true

    printf '\nCloud server inventory:\n'
    ssh -T -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -- "$ssh_target" 'sh -s' <<'REMOTE_CHECK'
id -un
if [ -r /etc/os-release ]; then sed -n '/^PRETTY_NAME=/p' /etc/os-release; fi
if command -v ss >/dev/null; then
    ss -ltn '( sport = :80 or sport = :443 or sport = :18080 )'
else
    printf 'ss is unavailable.\n'
fi
for app in caddy nginx apache2 httpd docker; do
    command -v "$app" || true
done
REMOTE_CHECK
    exit
fi

if ! command -v caddy >/dev/null; then
    printf 'Caddy 2.10 or later is required on the recognition host.\n' >&2
    exit 1
fi

if ! curl --noproxy '*' -fsS --max-time 5 -o /dev/null \
    http://127.0.0.1:8000/v1/health; then
    printf 'The recognition service did not respond at 127.0.0.1:8000.\n' >&2
    exit 1
fi

if lsof -nP -iTCP:18000 -sTCP:LISTEN >/dev/null 2>&1; then
    printf 'Port 18000 is already in use. Check the existing listener before starting this relay.\n' >&2
    exit 1
fi

if [[ "$mode" = guarded ]]; then
    ssh -T -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -- "$ssh_target" 'sh -s' <<'CHECK_FORWARDING'
set -eu
read -r client_addr client_port server_addr server_port <<EOF
$SSH_CONNECTION
EOF
effective=$(/usr/sbin/sshd -T -C "user=$(id -un),host=$client_addr,addr=$client_addr,laddr=$server_addr,lport=$server_port")
printf '%s\n' "$effective" | awk '
    $1 == "gatewayports" && ($2 == "no" || $2 == "clientspecified") { allowed=1 }
    END { if (!allowed) { print "SSHD would expose the remote port publicly; relay stopped." > "/dev/stderr"; exit 1 } }
'
CHECK_FORWARDING
fi

caddy validate --config "$caddy_config" --adapter caddyfile
caddy run --config "$caddy_config" --adapter caddyfile &
caddy_pid=$!

cleanup() {
    kill "$caddy_pid" 2>/dev/null || true
    wait "$caddy_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

proxy_ready=false
for attempt in {1..10}; do
    if ! kill -0 "$caddy_pid" 2>/dev/null; then
        break
    fi
    if curl --noproxy '*' -fsS --max-time 1 -o /dev/null \
        http://127.0.0.1:18000/v1/health 2>/dev/null; then
        proxy_ready=true
        break
    fi
    sleep 1
done

if [[ "$proxy_ready" != true ]]; then
    printf 'The loopback proxy did not respond at 127.0.0.1:18000.\n' >&2
    exit 1
fi

printf 'Opening the relay to %s. Press Ctrl+C to stop it.\n' "$ssh_target"
ssh -N -T \
    -o StrictHostKeyChecking=yes \
    -o ExitOnForwardFailure=yes \
    -o ConnectTimeout=10 \
    -o ServerAliveInterval=20 \
    -o ServerAliveCountMax=3 \
    -R 127.0.0.1:18080:127.0.0.1:18000 \
    -- "$ssh_target"
