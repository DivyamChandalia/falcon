# Falcon resource service administration

Falcon clients use the read-only service at
`http://node1.yoda.hyperverge.org:30081`. It is the sole poller of the local
kube-state-metrics endpoint and the sole owner of the 24-hour allocation
history (GPU count, VRAM, CPU cores, and memory). Existing per-user SQLite
databases are neither migrated nor deleted; their additive CPU/memory columns
are upgraded in place when opened by a new client.

## Installation on node1

The following block is directly copy-pastable. It clones the published `main`
branch, installs that checkout into an isolated system virtual environment,
copies its unit files, and creates the locked-down service identity:

```console
git clone --branch main --single-branch \
  https://github.com/DivyamChandalia/falcon.git falcon-resource-service
cd falcon-resource-service
sudo python3 -m venv /opt/falcon-resource-service
sudo /opt/falcon-resource-service/bin/python -m pip install --upgrade \
  .
getent passwd falcon-resource >/dev/null || sudo useradd --system \
  --home /var/lib/falcon-resource-service --shell /usr/sbin/nologin \
  falcon-resource
sudo install -m 0644 deploy/falcon-resource-service.{socket,service} \
  /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/falcon-resource-service.{socket,service}
sudo systemctl daemon-reload
sudo systemctl enable --now falcon-resource-service.socket falcon-resource-service.service
```

The socket is fixed to private address `192.168.1.117:30081`, uses
`Accept=no`, and is passed to the single long-running service. The process also
holds an exclusive lock in `/var/lib/falcon-resource-service`, so a manually
started second publisher cannot open the history database. Do not expose port
30081 outside the trusted private cluster network.

`falcon setup` only writes user configuration and shell completion. It does
not request sudo or install this system service.

## Verification and rollout

Install and verify the server before rolling out clients whose new default is
`cluster.resource_service_url`. From node1 and from a Coder Pod, run:

```console
curl --fail http://node1.yoda.hyperverge.org:30081/healthz
curl --fail http://node1.yoda.hyperverge.org:30081/v1/snapshot
curl -N http://node1.yoda.hyperverge.org:30081/v1/stream
```

The stream sends one initial snapshot, then a new event only when resource
state changes. While idle it sends a `: keepalive` comment every 15 seconds so
the server notices disconnected clients; SSE clients ignore comments. `systemctl status falcon-resource-service` should show
one service, and `/healthz` exposes the revision, subscriber count, history
size, freshness, and upstream-request count. With several clients connected,
the upstream count must still increase only once per five-second interval.

Snapshots also carry `queue`: unbound pending Pods in creation order, each with
its awaited GPU model. The field is additive within schema v1, so older clients
ignore it. Clients talking to a service that predates it show the Resources
pending queue as unavailable until the service is redeployed.

## Troubleshooting a hang

If `/healthz` stops answering, dump every thread's stack before restarting:

```console
kill -USR1 "$(pgrep -f falcon-resource-server)"
```

The stacks go to the service's stderr (`journalctl -u falcon-resource-service`
under systemd). Ctrl+C and SIGTERM shut the server down without waiting for open
streams.

## Upgrading

From the checkout made during installation, pull `main`, reinstall, and
restart only the service. The socket unit keeps listening, so clients
reconnect on their own:

```console
cd falcon-resource-service
git pull --ff-only
sudo /opt/falcon-resource-service/bin/python -m pip install --upgrade .
sudo systemctl restart falcon-resource-service.service
curl --fail http://node1.yoda.hyperverge.org:30081/healthz
```

If unit files changed in the release, copy them again and run
`sudo systemctl daemon-reload` before restarting.

Upgraded clients safely stop their own positively identified legacy history
process. Administrators should audit collectors owned by users who have not
yet upgraded (for example, processes whose command line contains
`-m falcon.resources_history`) and ask those users to upgrade before stopping
them. Do not remove their personal SQLite files.

For deployments without this server, explicitly configure:

```yaml
cluster:
  resource_service_url: null
```

That setting retains the legacy direct kube-state-metrics/Kubernetes and local
history behavior.
