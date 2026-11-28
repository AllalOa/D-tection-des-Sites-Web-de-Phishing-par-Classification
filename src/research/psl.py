"""
src/research/psl.py - Décomposition de domaine basée sur la Public Suffix List (PSL).

Ce module fournit une décomposition robuste et 100 % hors ligne des noms d'hôtes selon
les spécifications de la Public Suffix List (Mozilla / publicsuffix.org).

Définitions formelles :
- Hostname (FQDN ou IP) : Nom réseau complet de l'hôte (ex: 'subdomain.example.co.uk', '192.168.1.1').
- Public Suffix (eTLD) : Extension sous laquelle un utilisateur peut directement enregistrer un domaine
  (ex: 'com', 'co.uk', 'com.au', 'asso.fr', 'org', 'github.io').
- Registrable Domain (eTLD+1) : Domaine enregistrable = domaine de second niveau + suffixe public
  (ex: 'example.com', 'bbc.co.uk', 'example.com.au').
- Subdomain : Ensemble des étiquettes situées à gauche du domaine enregistrable
  (ex: 'subdomain' dans 'subdomain.example.co.uk', '' dans 'bbc.co.uk').
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Optional, Tuple
from urllib.parse import urlsplit

import tldextract


@dataclass(frozen=True)
class DomainDecomposition:
    """Résultat immuable de la décomposition d'un nom d'hôte."""
    raw_host: str
    hostname: str
    subdomain: str
    domain: str             # Domaine enregistrable (ex: 'bbc.co.uk')
    suffix: str             # Suffixe public (ex: 'co.uk')
    subdomains: Tuple[str, ...]
    no_of_subdomains: int
    is_ip: bool
    ip_version: Optional[int]


# tldextract ships a versioned PSL snapshot. Disable remote list URLs and
# caching so parsing remains deterministic and never performs network access.
_PSL_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    cache_dir=None,
    include_psl_private_domains=True,
)


def _is_ip(host: str) -> Tuple[bool, Optional[int]]:
    """Vérifie si host est une adresse IPv4 ou IPv6 valide."""
    clean_host = host.strip("[]")
    try:
        ip = ipaddress.ip_address(clean_host)
        return True, ip.version
    except ValueError:
        return False, None


def decompose_domain(hostname: str) -> DomainDecomposition:
    """
    Décompose un nom d'hôte ou FQDN selon la Public Suffix List.

    Parameters
    ----------
    hostname : str
        Le nom d'hôte brut ou normalisé (ex: 'www.subdomain.example.co.uk', '192.168.1.1').

    Returns
    -------
    DomainDecomposition
        Objet structuré contenant hostname, subdomain, domain, suffix, etc.
    """
    raw_host = str(hostname) if hostname is not None else ""
    cleaned = raw_host.strip().lower()

    # Strip user information, then recognize IP literals before handling ports.
    if "@" in cleaned:
        cleaned = cleaned.rsplit("@", 1)[-1]

    # Retirer le point final éventuel
    cleaned = cleaned.rstrip(".")

    is_ip_addr, ip_ver = _is_ip(cleaned)
    if is_ip_addr:
        cleaned = ipaddress.ip_address(cleaned.strip("[]")).compressed
    if not is_ip_addr and cleaned.startswith("["):
        try:
            authority = urlsplit(f"//{cleaned}")
            cleaned = authority.hostname or cleaned
            is_ip_addr, ip_ver = _is_ip(cleaned)
            if is_ip_addr:
                cleaned = ipaddress.ip_address(cleaned).compressed
        except ValueError:
            pass
    if not is_ip_addr and ":" in cleaned:
        # A non-IP host can contain one colon only as an optional port separator.
        cleaned = cleaned.split(":", 1)[0]
        is_ip_addr, ip_ver = _is_ip(cleaned)

    if is_ip_addr:
        return DomainDecomposition(
            raw_host=raw_host,
            hostname=cleaned,
            subdomain="",
            domain=cleaned,
            suffix="",
            subdomains=(),
            no_of_subdomains=0,
            is_ip=True,
            ip_version=ip_ver,
        )

    if not cleaned:
        return DomainDecomposition(
            raw_host=raw_host,
            hostname=cleaned,
            subdomain="",
            domain=cleaned,
            suffix="",
            subdomains=(),
            no_of_subdomains=0,
            is_ip=False,
            ip_version=None,
        )

    result = _PSL_EXTRACTOR(cleaned)
    matched_suffix = result.suffix
    registrable_domain = result.top_domain_under_public_suffix or cleaned
    subdomain_str = result.subdomain
    subdomain_labels = tuple(subdomain_str.split(".")) if subdomain_str else ()

    # PSL's prevailing wildcard rule treats an otherwise unknown final label
    # as a public suffix; mirror that behavior when no suffix is returned.
    if not matched_suffix:
        labels = cleaned.split(".")
        if len(labels) > 1:
            matched_suffix = labels[-1]
            registrable_domain = ".".join(labels[-2:])
            subdomain_labels = tuple(labels[:-2])
            subdomain_str = ".".join(subdomain_labels)

    return DomainDecomposition(
        raw_host=raw_host,
        hostname=cleaned,
        subdomain=subdomain_str,
        domain=registrable_domain,
        suffix=matched_suffix,
        subdomains=subdomain_labels,
        no_of_subdomains=len(subdomain_labels),
        is_ip=False,
        ip_version=None,
    )


def get_public_suffix(host: str) -> str:
    """Retourne l'extension publique (ex: 'co.uk', 'com')."""
    return decompose_domain(host).suffix


def get_registrable_domain(host: str) -> str:
    """Retourne le domaine enregistrable (ex: 'bbc.co.uk', 'example.com')."""
    return decompose_domain(host).domain


def count_subdomains_psl(host: str, exclude_www: bool = True) -> int:
    """
    Compte rigoureusement le nombre de sous-domaines via la PSL.

    Parameters
    ----------
    host : str
    exclude_www : bool, default=True
        Si True, l'étiquette 'www' n'est pas comptabilisée comme sous-domaine.
    """
    decomp = decompose_domain(host)
    if decomp.is_ip or not decomp.subdomains:
        return 0
    sub_labels = decomp.subdomains
    if exclude_www:
        sub_labels = tuple(lbl for lbl in sub_labels if lbl != "www")
    return len(sub_labels)
