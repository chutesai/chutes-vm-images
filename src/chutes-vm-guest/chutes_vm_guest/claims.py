"""Exact offline validator-envelope verification before BYOVM networking."""
import base64
import hashlib
import json
import re
from datetime import datetime,timezone
from uuid import UUID
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import ec

FIELDS=frozenset({"schema","version","reservation_id","token_id","owner_hotkey","host_id","host_key_generation","server_id","role","compute_type","tee_type","process_incarnation","boot_generation","image_sha256","image_version","profile_id","launch_nonce","release_target_sha256","issued_at","expires_at","vm_workload_id","vm_artifact_id","workload_owner_user_id","vm_launch_generation","artifact_root_sha256","artifact_kernel_sha256","artifact_initrd_sha256","artifact_cmdline_sha256","verity_root_hash","boot_config_sha256","mount_declarations_sha256","guest_integration_version","platform_release_channel","platform_release_id","platform_contract_sha256","requested_vcpus","requested_memory_mib","requested_scratch_gb","allow_external_egress","allowed_custody_policy_ids","ssh_enabled"})


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")


def parse_exact_signed_vm_claims(envelope, public_key_pem, *, now=None, minimum_key_epoch=1):
    if not isinstance(envelope,dict) or set(envelope)!={"schema","version","key_id","key_epoch","claims","claims_sha256","signature"} or envelope["schema"]!="chutes.vm-signed-launch-claims.v1" or type(envelope["version"]) is not int or envelope["version"]!=1 or len(canonical(envelope))>256*1024:
        raise ValueError("vm_claims_signature_invalid")
    claims=envelope["claims"]
    if not isinstance(claims,dict) or set(claims)!=FIELDS or claims["schema"]!="chutes.td-launch-reservation" or claims["version"]!=4 or claims["role"]!="vm" or claims["compute_type"]!="cpu" or claims["tee_type"] not in {"tdx","sev-snp"}:
        raise ValueError("vm_claims_shape_invalid")
    for name in ("vm_workload_id","vm_artifact_id","workload_owner_user_id","process_incarnation","reservation_id","token_id"):
        if str(UUID(claims[name]))!=claims[name]: raise ValueError("vm_claims_identity_invalid")
    for name in ("host_key_generation","boot_generation","vm_launch_generation","requested_vcpus","requested_memory_mib","requested_scratch_gb"):
        if type(claims[name]) is not int or claims[name]<1: raise ValueError("vm_claims_generation_invalid")
    for name in FIELDS:
        if name.endswith("sha256") or name=="verity_root_hash":
            if not isinstance(claims[name],str) or not re.fullmatch(r"[0-9a-f]{64}",claims[name]): raise ValueError("vm_claims_digest_invalid")
    if type(claims["ssh_enabled"]) is not bool or type(claims["allow_external_egress"]) is not bool or claims["server_id"]!="vm-"+claims["process_incarnation"] or claims["image_sha256"]!=claims["artifact_root_sha256"]:
        raise ValueError("vm_claims_identity_invalid")
    if len(base64.b64decode(claims["launch_nonce"],validate=True))!=32: raise ValueError("vm_claims_nonce_invalid")
    # Advisory window: the validator's nonce, one-use and lease state is the freshness authority
    # (docs/guest-time-and-freshness.md).
    issued=datetime.fromisoformat(claims["issued_at"].replace("Z","+00:00"));expires=datetime.fromisoformat(claims["expires_at"].replace("Z","+00:00"))
    now=now or datetime.now(timezone.utc)
    if issued.tzinfo is None or expires.tzinfo is None or not issued<=now<expires or (expires-issued).total_seconds()>900: raise ValueError("vm_claims_expired")
    policies=claims["allowed_custody_policy_ids"]
    if not isinstance(policies,list) or len(policies)>16 or len(set(policies))!=len(policies) or any(not isinstance(p,str) or not re.fullmatch(r"[a-f0-9]{64}",p) for p in policies):
        raise ValueError("VM approved custody policies must be canonical and bounded")
    key=serialization.load_pem_public_key(public_key_pem)
    if not isinstance(key,ec.EllipticCurvePublicKey) or not isinstance(key.curve,ec.SECP256R1): raise ValueError("vm_claims_key_invalid")
    key_id=hashlib.sha256(key.public_bytes(serialization.Encoding.DER,serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()
    if envelope["key_id"]!=key_id or type(envelope["key_epoch"]) is not int or envelope["key_epoch"]<minimum_key_epoch or envelope["claims_sha256"]!=hashlib.sha256(canonical(claims)).hexdigest(): raise ValueError("vm_claims_signature_invalid")
    key.verify(base64.b64decode(envelope["signature"],validate=True),canonical(claims),ec.ECDSA(hashes.SHA256()))
    return claims
