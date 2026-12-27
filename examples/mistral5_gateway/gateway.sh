#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start, stop and validate the loopback-only Nano intranet gateway.
# All TLS and HTTP traffic stays on 127.0.0.1. Reach it through an SSH forward.
set -euo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:-}"
LISTEN_PORT=18443
REDIRECT_PORT=18444
UPSTREAM_PORT=8000
STATE_DIR="$HOME/nano_service"
NGINX_PATH=''

die() { echo "gateway: $*" >&2; exit 1; }
usage() { die "usage: $0 {check|start|stop|verify} [--port N] [--redirect-port N] [--upstream-port N] [--state-dir DIR] [--nginx PATH]"; }

[[ $# -gt 0 ]] || usage
shift
while [[ $# -gt 0 ]]; do
    [[ $# -ge 2 && -n $2 ]] || usage
    case "$1" in
        --port) LISTEN_PORT="$2" ;;
        --redirect-port) REDIRECT_PORT="$2" ;;
        --upstream-port) UPSTREAM_PORT="$2" ;;
        --state-dir) STATE_DIR="$2" ;;
        --nginx) NGINX_PATH="$2" ;;
        *) usage ;;
    esac
    shift 2
done

validate_port() {
    local name="$1" value="$2"
    case "$value" in
        ''|0*|*[!0-9]*|??????*) die "$name must be a port number without leading zeros" ;;
    esac
    if [ "$value" -lt 1 ] || [ "$value" -gt 65535 ]; then
        die "$name must be between 1 and 65535"
    fi
}

validate_port --port "$LISTEN_PORT"
validate_port --redirect-port "$REDIRECT_PORT"
validate_port --upstream-port "$UPSTREAM_PORT"
if [ "$LISTEN_PORT" = "$REDIRECT_PORT" ] || [ "$LISTEN_PORT" = "$UPSTREAM_PORT" ] || [ "$REDIRECT_PORT" = "$UPSTREAM_PORT" ]; then
    die "gateway, redirect and upstream ports must be distinct"
fi

resolve_bin() {
    local candidate
    if [[ -n $NGINX_PATH ]]; then
        [[ $NGINX_PATH == /* && -x $NGINX_PATH ]] && "$NGINX_PATH" -v >/dev/null 2>&1 || return 1
        echo "$NGINX_PATH"
        return 0
    fi
    for candidate in "$(command -v nginx 2>/dev/null || true)" /usr/sbin/nginx /usr/local/sbin/nginx; do
        if [ -n "$candidate" ] && [ -x "$candidate" ] && "$candidate" -v >/dev/null 2>&1; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

resolve_module() {
    local candidate bin_prefix
    local bin
    bin="$(resolve_bin)" || return 1
    bin_prefix="$(dirname "$(dirname "$bin")")"
    for candidate in \
        "$bin_prefix/lib/nginx/modules/ngx_http_perl_module.so" \
        "$bin_prefix/lib64/nginx/modules/ngx_http_perl_module.so" \
        "$bin_prefix/modules/ngx_http_perl_module.so" \
        /usr/lib/nginx/modules/ngx_http_perl_module.so \
        /usr/lib64/nginx/modules/ngx_http_perl_module.so \
        /usr/share/nginx/modules/ngx_http_perl_module.so \
        "$ROOT/modules/ngx_http_perl_module.so"; do
        if [ -r "$candidate" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

sed_escape() {
    printf '%s' "$1" | sed -e 's/[\\&|]/\\&/g'
}

stage() {
    command -v openssl >/dev/null 2>&1 || die "openssl is required to create the placeholder certificate"
    mkdir -p "$ROOT/tls" "$ROOT/logs" "$ROOT/tmp/body" "$ROOT/tmp/proxy" \
        "$ROOT/tmp/fcgi" "$ROOT/tmp/uwsgi" "$ROOT/tmp/scgi"
    chmod 700 "$ROOT/tls" "$ROOT/logs" "$ROOT/tmp"
    if [ ! -e "$ROOT/tls/gateway.crt" ] && [ ! -e "$ROOT/tls/gateway.key" ]; then
        (
            umask 077
            openssl req -x509 -newkey rsa:2048 -nodes \
                -keyout "$ROOT/tls/gateway.key" -out "$ROOT/tls/gateway.crt" \
                -days 365 -subj "/CN=nano-gateway" \
                -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" >/dev/null 2>&1
        ) || die "could not create the placeholder TLS certificate"
        chmod 600 "$ROOT/tls/gateway.key"
    elif [ ! -s "$ROOT/tls/gateway.crt" ] || [ ! -s "$ROOT/tls/gateway.key" ]; then
        die "incomplete certificate pair; inspect tls before starting"
    fi
}

patch_config() {
    local module root_esc module_esc
    resolve_bin >/dev/null || die "nginx not found; install nginx and libnginx-mod-http-perl or use --nginx"
    module="$(resolve_module)" || die "ngx_http_perl_module.so not found; install libnginx-mod-http-perl"
    root_esc="$(sed_escape "$ROOT")"
    module_esc="$(sed_escape "$module")"
    # Fill the loopback ports, the system module path and this checkout's TLS
    # paths into a private config copy so the checked-in nginx.conf stays
    # portable and has fixed loopback defaults.
    sed -e "s|listen 127.0.0.1:18443 ssl;|listen 127.0.0.1:${LISTEN_PORT} ssl;|" \
        -e "s|listen 127.0.0.1:18444;|listen 127.0.0.1:${REDIRECT_PORT};|" \
        -e "s|https://127.0.0.1:18443|https://127.0.0.1:${LISTEN_PORT}|g" \
        -e "s|http://127.0.0.1:8000|http://127.0.0.1:${UPSTREAM_PORT}|g" \
        -e "s|ssl_certificate tls/gateway.crt;|ssl_certificate ${root_esc}/tls/gateway.crt;|" \
        -e "s|ssl_certificate_key tls/gateway.key;|ssl_certificate_key ${root_esc}/tls/gateway.key;|" \
        -e "s|load_module modules/ngx_http_perl_module.so;|load_module ${module_esc};|" \
        "$ROOT/nginx.conf" > "$ROOT/tmp/nginx.conf"
}

nginx_cmd() {
    local bin
    bin="$(resolve_bin)" || die "nginx not found; install nginx and libnginx-mod-http-perl or use --nginx"
    "$bin" -p "$ROOT/" -c "$ROOT/tmp/nginx.conf" "$@"
}

# Never signal a PID just because tmp/nginx.pid contains it: the PID must
# belong to this user and be an nginx master started for this exact prefix and
# private config.
is_owned_master() {
    local pid="$1" uid cmd
    [[ $pid =~ ^[1-9][0-9]*$ ]] && [ -r "/proc/$pid/status" ] || return 1
    uid="$(awk '/^Uid:/{print $2; exit}' "/proc/$pid/status" 2>/dev/null || true)"
    [ "$uid" = "$(id -u)" ] || return 1
    cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    case "$cmd" in
        "nginx: master process "*" -p $ROOT/ -c $ROOT/tmp/nginx.conf"|"nginx: master process "*" -p $ROOT/ -c $ROOT/tmp/nginx.conf "*) return 0 ;;
    esac
    return 1
}

case "$ACTION" in
    check)
        stage
        patch_config
        perl -c "$ROOT/perl/nano_policy.pm" >/dev/null || die "perl policy syntax check failed"
        nginx_cmd -t
        ;;
    start)
        if [ -s "$ROOT/tmp/nginx.pid" ]; then
            pid="$(<"$ROOT/tmp/nginx.pid")"
            if is_owned_master "$pid"; then
                die "gateway already running as PID $pid"
            fi
            die "unverified existing pid file; inspect tmp/nginx.pid before starting"
        fi
        stage
        patch_config
        nginx_cmd -t
        nginx_cmd
        echo "gateway listening on https://127.0.0.1:${LISTEN_PORT} (loopback only)"
        ;;
    stop)
        if [ -s "$ROOT/tmp/nginx.pid" ]; then
            pid="$(<"$ROOT/tmp/nginx.pid")"
            if is_owned_master "$pid"; then
                kill -QUIT "$pid"
                echo "requested graceful gateway shutdown; verify exit before restarting"
            else
                echo "gateway not running (ignoring stale pid file)"
            fi
        else
            echo "gateway not running"
        fi
        ;;
    verify)
        exec python3 "$ROOT/verify_gateway.py" \
            --port "$LISTEN_PORT" \
            --redirect-port "$REDIRECT_PORT" \
            --key-file "$STATE_DIR/api.key" \
            --ca-file "$ROOT/tls/gateway.crt"
        ;;
    *)
        usage
        ;;
esac
