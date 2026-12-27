# Nano intranet gateway (portable source)

This directory is the portable source for the loopback-only TLS gateway in
front of the Nano text service. It contains no binaries and no credentials.
The service itself stays on `127.0.0.1:8000` and still validates the Bearer
token; the gateway adds TLS, a narrow route surface, a JSON field whitelist and
per-credential admission control.

## Security controls

| Control | Implementation |
| --- | --- |
| TLS termination | `127.0.0.1:18443` with a self-signed placeholder certificate created on first start under `tls/` (key mode `0600`) |
| Loopback only | Every `listen` is `127.0.0.1`; the plaintext `:18444` listener only redirects to the TLS endpoint |
| Bearer passthrough | `Authorization` is forwarded unchanged; the service decides `401`; access logging is off |
| Per-credential limit | `limit_req_zone $nano_auth_key` with `5r/s`, `burst=10`, `limit_req_status 429`; the header is parsed into its Bearer token first, so scheme case and repeated whitespace share one bucket, and missing/malformed headers share the `invalid` bucket instead of bypassing the limiter |
| Request body limit | `client_max_body_size 2m`; larger bodies get `413` |
| Routes | only `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`; `/health` and `/metrics` are backend-local probes and return `404` on the gateway; everything else is `404` |
| Field whitelist | `perl/nano_policy.pm` validates the two POST bodies: JSON object, UTF-8, top-level fields limited to `model`, `messages`/`prompt`, `max_tokens`, `temperature`, `reasoning_effort`, `include_reasoning`, `stream`, `n` (must be `1`), `tools`, `tool_choice`, `response_format`; unknown fields get `400` |
| Logging | nginx access log is off; the policy module never logs bodies, headers or keys; the verification script prints only check results |
| Certificate verification | `verify_gateway.py` always verifies the gateway certificate and hostname against `--ca-file`; it has no unverified TLS mode and no code path that copies a key off the host |

`api.key`, `auth.yaml`, `server.json`, prompts and generated text are not part
of this directory. The gateway does not read `api.key`; only the verification
script reads it, on the same host, into memory. The key is never placed in
argv, the environment, a URL or output. Request bodies are never printed.

## Runtime requirements

Use a system-packaged nginx with the Perl module. On Ubuntu 22.04 (the target
stack), with root:

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends nginx-core libnginx-mod-http-perl
nginx -v
ls -l /usr/lib/nginx/modules/ngx_http_perl_module.so
```

The gateway only needs `nginx`, the `ngx_http_perl_module.so` module, the
matching `nginx.pm`/`auto/nginx/nginx.so` Perl support (provided by
`libnginx-mod-http-perl`), `openssl`, `perl` with core `JSON::PP`, and
`python3`. `gateway.sh` looks for the system nginx and module automatically;
use `--nginx /absolute/path/to/nginx` to select a different system build. There are no bundled
binaries in this directory.

If the target account has no root, download the same Ubuntu 22.04 packages
through the configured, signature-checked apt sources and unpack them into a
user-owned prefix instead of adding an unexplained binary:

```bash
PREFIX="$HOME/gateway-runtime"
mkdir -p "$PREFIX/packages" "$PREFIX/root"
(cd "$PREFIX/packages" && apt-get download nginx-core libnginx-mod-http-perl)
for deb in "$PREFIX"/packages/*.deb; do dpkg-deb -x "$deb" "$PREFIX/root"; done
```

This uses the host's authenticated apt metadata (run `apt-get update` first if
the package lists are stale); do not fetch package URLs by hand. Adjust the
unpacked Perl directory to the active Perl version. This rootless layout needs
the package's Perl files visible to the gateway's `perl_modules perl;` path:
symlink `perl/nginx.pm` and `perl/auto` in the deployed gateway directory to
the unpacked
`$PREFIX/root/usr/lib/aarch64-linux-gnu/perl5/5.34/...` files, and run with
`--nginx "$PREFIX/root/usr/sbin/nginx"` on `check` and `start`. The installed-system case needs
neither the symlinks nor `--nginx`.

## Start, verify and stop on the target

Copy this directory (no credentials, no binaries) to the target outside the
repository and run from the gateway directory:

```bash
cd "$HOME/nano-gateway"
chmod +x gateway.sh verify_gateway.py
./gateway.sh check
./gateway.sh start
```

Defaults are TLS on `127.0.0.1:18443`, plaintext redirect on
`127.0.0.1:18444`, upstream `127.0.0.1:8000`. To override the defaults, pass
the same port options to `check`, `start` and `verify`. For example, instead of the default start above:

```bash
./gateway.sh start --port 18443 --redirect-port 18444 --upstream-port 8000
./gateway.sh verify --state-dir "$STATE_DIR"
```

Run verification **on the gateway host**. To run it on a remote target, execute it
there over SSH instead of opening a local forward and reading the key
remotely:

```bash
ssh "${GATEWAY_HOST:?set the SSH host}" 'cd "$HOME/nano-gateway" && ./gateway.sh verify'
```

`gateway.sh verify` defaults to `--state-dir "$HOME/nano_service"`. It passes only the key file path to `verify_gateway.py`; the
script reads that file into memory, uses it in the `Authorization` header, and
prints only statuses. Before reading, it checks that the key path is a regular
file (not a symlink), owned by the current user, not accessible by group or
others, and contains only printable ASCII without whitespace. It verifies the
TLS certificate against `tls/gateway.crt` (no unverified TLS path). Expected
output:

```text
PASS plaintext redirect: HTTP 308
PASS disallowed route: HTTP 404
PASS blocked backend probe /health: HTTP 404
PASS blocked backend probe /metrics: HTTP 404
PASS missing API key: HTTP 401
PASS oversized request: HTTP 413
PASS unknown field: HTTP 400
PASS n != 1: HTTP 400
PASS route field mismatch: HTTP 400
PASS normal request: HTTP 200
PASS per-credential rate limit: header variants share one bucket (HTTP 429)
gateway verification passed
```

The tests do not start a generation or touch the NPU. Replace the placeholder
certificate with an internal CA-issued certificate for real use; keep the TLS
listener on loopback and do not change the bind address.

Stop and roll back without touching the service:

```bash
cd "$HOME/nano-gateway"
./gateway.sh stop
```

`stop` requests graceful shutdown of the PID in `tmp/nginx.pid` only after checking that it belongs
to the current user and is an nginx master started for this exact `-p` prefix
and `tmp/nginx.conf`; a stale or recycled PID is left alone. It does not stop,
restart or reconfigure the Nano service. Verify that the master and its listeners have exited before restarting.

## Mock verification without the service or NPU

Only use a throwaway directory on the target, independent loopback ports, a
fake backend and a generated fake key. This path never reads `api.key`.
When using a rootless unpacked runtime, replace `PREFIX` and add the `perl/`
symlinks described above and append `--nginx "$PREFIX/root/usr/sbin/nginx"` to the start command.

```bash
TMP="$(mktemp -d "${TMPDIR:-/tmp}/gateway-mock.XXXXXX")"
cp -r examples/mistral5_gateway "$TMP/gateway"
cd "$TMP/gateway"
./gateway.sh start --port 28443 --redirect-port 28444 --upstream-port 28080
python3 verify_gateway.py --port 28443 --redirect-port 28444 --mock-upstream 28080
./gateway.sh stop
```

`--mock-upstream` starts a fake backend with a random token for the duration
of the check. The rate-limit check uses a separate random fake token and sends
`Bearer`, `bearer`, `BEARER` and repeated-whitespace variants; `429` must be
observed for the shared bucket. The check uses an invalid credential and
requires only 401 and 429 responses. It is not a test of multi-tenant isolation.

## Tests

The repository unit tests for this source are CPU-only and use a fake key and
mock requests; they do not start nginx, the Nano service or an NPU. Run them
with the repository's normal CPU test command, for example on the target:

```bash
nice -n 19 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python3 -m pytest -q tests/ut/tools/test_mistral5_gateway.py
```

They cover the JSON field whitelist (including long valid bodies and invalid
UTF-8), the route list (no `/health` or `/metrics` location), private
regular-file key checks, TLS certificate verification and the `stop` PID
ownership gate.

## Boundaries and known limitations

- The gateway is an internal evaluation front end, not a public API. It has
  one Bearer key from the service, no client-certificate auth and no
  multi-tenant isolation. Do not expose it beyond loopback/SSH forwards.
- `/health` and `/metrics` are deliberately not routed by the gateway; use
  them only on the backend loopback interface. The gateway exposes only the
  three client routes above.
- The field whitelist is a top-level JSON key whitelist for the two POST
  generation routes. Nested message/tool objects are forwarded for the
  service to validate.
- The rate limiter uses an nginx shared-memory zone. Valid-but-unknown token
  values can still create buckets up to the shared-memory zone limit; missing
  and malformed headers do not create unbounded distinct keys.
- `access_log` is off. nginx's error log is kept at `warn` for operation, and
  nginx can include the request line on errors; it never logs the
  `Authorization` header or request bodies. Do not put credentials in URLs.
- The self-signed certificate is a placeholder created on first start. The
  verification script pins it through `--ca-file`; it does not disable
  certificate or hostname verification.
- This source does not modify `examples/serve_mistral5.py`, the supervisor,
  the service state directory or any model deployment configuration.
