# chutes-provision

The provisioning service inside Chutes confidential guests with owner access. After the owner's
client has verified the guest's attestation evidence and pinned its TLS key, it uses this
service, over that same attested TLS channel, to install the owner's SSH key, add the owner's
WireGuard peer, deliver keys for encrypted images and volumes, and read secrets the placed
workload (a placement: the chute or job the Chutes validator runs on the guest) published for its
owner.

## What it checks

- The service is reachable only over TLS with the guest's attestation key, the key the attestation
  service binds into every quote (`/etc/attestation-service/certs/server.crt`), so the host cannot
  intercept it.
- `POST /provision`, `POST /wg/peer` and `GET /provision/owner-secrets` accept a request only
  with a provisioning token: an ES256 JWT the Chutes validator signs with its launch-config key,
  verified against the public key the build bakes (`/etc/chutes-provision/validator.pub`) and
  bound to this guest's server id. The Chutes validator decides which owner receives a token;
  the guest checks the token, not an owner-held key.
- The image and volume key routes take no token: a key is accepted only while a placement awaits
  it, and only when it matches the launch's signed recipient (an image key) or the volume's key
  check (a volume key).
- A token for a placed workload (`workload_owner`) gives access to that workload's container
  only: the owner's key goes to the job's sshd (port 2202) and the job's ports are reachable over
  the WireGuard overlay. The guest login account is written only for a maintenance token
  (`guest_ops`) bound to the current boot of an idle guest, and never on a workload-only image
  (the GPU guest, the BYOVM images). An image built without the account (an inventory with
  `guest_login_enabled: false`, as every vms.chutes.ai site image is) has no such user, sudo
  entry or guest sshd, and its service (`PROVISION_GUEST_LOGIN=false`, also the service's default)
  refuses every `guest_ops` token on every token route (403 on an idle boot; a placed boot refuses
  it for its scope first).
- `POST /provision` consumes its token: a token is used once per boot, even across a restart of
  the service. The endpoint accepts one provision per boot (per placement for a workload) unless
  the image enables re-provisioning (`PROVISION_ALLOW_REPROVISION=true`).
- Keys, secrets, peers and markers live only in guest memory (tmpfs); a reboot clears them.
- On an isolated endpoint's placement every token route answers 403, whatever the token.

The token authorizes; it does not encrypt. Confidentiality comes from the TEE and the attested
TLS channel.

## Install

Images with owner access copy `chutes_provision/` to `/opt/chutes-provision` and run
`python -m chutes_provision.service` from the virtualenv `/opt/chutes-guest/venv` as
`chutes-provision.service`, on port 8444 (`ansible/guest/roles/chutes-provision`). The unit does
not start without `/etc/chutes-provision/validator.pub`, and the build refuses to run without it.
Settings come from `/etc/chutes-provision/provision.env` (`config.py`). The BYOVM guest service
(`src/chutes-vm-guest`) embeds the same application with the same token check, in workload-only
mode: a token must also carry the VM's current placement binding, which names this guest's
TLS key; `POST /provision` also takes the owner's keys for the VM's encrypted mounts;
there is no `POST /image-key` or `POST /volume-key`.

For development, the repository root's `poetry install` (`make venv`) installs the package.

## Use

| Route | Token | What it does |
|---|---|---|
| `GET /health` | none | `{"status": "ok"}` |
| `GET /provision/status` | optional | Public status (provisioned, SSH host keys, the WireGuard endpoint); with a token, also the placement identifiers |
| `POST /provision` | required, single use | Installs `ssh_authorized_key` and, for the guest login account only, `secrets` |
| `POST /wg/peer` | required, reusable | Adds `client_pubkey` as a WireGuard peer and returns its overlay address |
| `GET /provision/owner-secrets` | required | The secrets the placed workload published for its owner |
| `POST /image-key`, `POST /volume-key` | none | The owner's key for an encrypted image or volume a placement awaits, checked against the signed launch |

```http
POST /provision HTTP/1.1
Authorization: Bearer <provisioning token>
Content-Type: application/json

{"ssh_authorized_key": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA... owner@laptop"}
```

## Test

The tests are in the repository's `tests/` directory; `make test` at the repository root runs
them (for example `tests/unit/test_provision_token_replay.py` and
`tests/unit/test_image_key_provision_route.py`).

## Layout

| Module | What it is |
|---|---|
| `service.py` | The HTTPS application, its routes, the WireGuard peer handling and the server entry point |
| `token.py` | Provisioning-token verification and the per-boot registry of used tokens |
| `config.py` | Settings, read from the environment |

## Licence

PolyForm Shield 1.0.0 (the repository's `LICENSE`).
