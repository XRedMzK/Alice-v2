"""Evidence/admission contracts, not an automated determination of legal rights.

The owner admits only the immutable M54 corpus to M55. A new source needs a
documented review, an independent effect measurement and explicit admission.
Unknown rights, access restrictions, privacy failures and bad quality fail closed.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re

CATEGORIES = ('verified', 'research_only', 'synthetic_verified', 'excluded')
CORPUS_SHA = '100dc606b60c3be47a3cbc528e2e24575053e6ded1e91704d99bbf119f4e9be1'
SHA = re.compile(r'^[0-9a-f]{64}$')


def complete(mapping, names):
    return isinstance(mapping, dict) and all(mapping.get(n) not in (None, '', [], {}) for n in names)


def classify(record):
    """Validate the review's evidence structure; human/source review stays required."""
    if not SHA.fullmatch(record.get('sha256', '')):
        return 'excluded', ['missing_source_SHA']
    access = record.get('access', {})
    if access.get('bypassed_restrictions') is not False or access.get('explicit_prohibition') is not False:
        return 'excluded', ['access_not_cleared']
    if record.get('privacy_screen') != 'passed' or record.get('quality_screen') != 'passed':
        return 'excluded', ['privacy_or_quality_not_cleared']
    review = record.get('rights_review', {})
    if review.get('status') != 'permitted_for_declared_experiment' or not complete(
            review, ('reviewer', 'scope', 'evidence_refs', 'limitations')):
        return 'excluded', ['no_documented_lawful_basis']
    proposed = record.get('proposed_category')
    if proposed == 'verified':
        if not complete(review, ('established_terms',)):
            return 'excluded', ['unknown_terms_are_not_permission']
        return 'verified', []
    if proposed == 'research_only':
        basis = review.get('legal_basis', {})
        if not complete(basis, ('jurisdiction', 'authority', 'applicability_facts',
                                'analysis', 'independent_sources', 'access_constraints')):
            return 'excluded', ['incomplete_research_basis_review']
        if record.get('local_only') is not True or record.get('distribution_allowed') is not False:
            return 'excluded', ['research_distribution_not_restricted']
        return 'research_only', []
    if proposed == 'synthetic_verified':
        generator = record.get('generator', {})
        if not complete(generator, ('model', 'version', 'parameters', 'timestamp_utc',
                                    'prompt_metadata', 'prompt_sha256', 'output_sha256')):
            return 'excluded', ['incomplete_generation_provenance']
        if generator['output_sha256'] != record['sha256'] or not SHA.fullmatch(generator['prompt_sha256']):
            return 'excluded', ['synthetic_SHA_binding_failed']
        checks = record.get('independent_verification', {})
        if not all(checks.get(n) == 'passed' for n in
                   ('facts_or_documented_no_claims', 'code_tests_or_documented_no_code',
                    'coherence', 'contradictions', 'repetition', 'exact_near_dedup')):
            return 'excluded', ['synthetic_independent_checks_incomplete']
        if not checks.get('evidence_refs') or record.get('self_generated_by_Alice') is not False:
            return 'excluded', ['synthetic_independence_not_established']
        if record.get('counts_as_independent_knowledge') is not False:
            return 'excluded', ['paraphrases_are_not_independent_knowledge']
        return 'synthetic_verified', []
    return 'excluded', ['not_an_admitted_category']


def main_admission(record, *, effect_receipt=None, owner_admission=None):
    category, reasons = classify(record)
    if category == 'excluded':
        return {'admitted': False, 'category': category, 'reasons': reasons}
    if (record.get('frozen_M54_manifest_sha256') == CORPUS_SHA
            and record['sha256'] == CORPUS_SHA and category == 'verified'):
        return {'admitted': True, 'category': category, 'reason': 'owner_M55_immutable_M54_scope'}
    effect, owner = effect_receipt or {}, owner_admission or {}
    bound = record['sha256']
    if (effect.get('source_sha256') != bound or effect.get('effect_measured') is not True
            or not complete(effect, ('baseline', 'treatment', 'metrics', 'budget_receipt_sha256'))
            or owner.get('source_sha256') != bound or owner.get('explicitly_admitted') is not True
            or owner.get('authority') != 'explicit_owner_instruction' or not owner.get('instruction_ref')
            or owner.get('effect_receipt_sha256') != object_sha(effect)):
        return {'admitted': False, 'category': category,
                'reasons': ['new_source_needs_measured_effect_and_explicit_bound_admission']}
    return {'admitted': True, 'category': category,
            'release_review_required': True, 'local_only': category == 'research_only'}


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def distribution_admission(records, release_review=None):
    """No automatic raw/weight release follows from experimental admission."""
    if not records or any(classify(r)[0] == 'excluded' for r in records):
        return False
    return bool(release_review and release_review.get('explicit_distribution_review_passed') is True
                and release_review.get('source_set_sha256') == object_sha(records))


def sha_file(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()
