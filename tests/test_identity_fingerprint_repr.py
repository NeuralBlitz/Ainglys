from ai_hub.api_principals import APIPrincipal

def test_principal_repr_does_not_display_credential_fingerprint():
    principal=APIPrincipal("client",frozenset({"read"}),"a"*64)
    assert "a"*64 not in repr(principal)
    assert principal.fingerprint=="a"*64
