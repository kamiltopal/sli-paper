# Phase 27: evidence index integrity verifier

Run against the private archive index, not against publicly redistributed raw data:

```
python -m unittest discover -s tests -p 'test_asoc_phase27_verify_evidence.py' -v
python -m scripts.asoc_phase27_verify_evidence --archive-dir <archive directory> --index <artifact_manifest.csv>
```

The archive directory must contain the original, unchanged named ZIPs, audit and patch files. Nested ZIP members use `outer.zip::inner.zip::member/path` locators. The verifier reads them without extracting or writing any data. It uses Python's standard library. A passing run proves file-byte consistency with the index, not independent training, correct statistical inference, or journal-submission completeness.

Keep private manifests and binary pools separate from the public repository. Only this script, its tests and this documentation should be committed. Final V6 table identifiers, row filters, and numerical reproduction are a separate manuscript-release gate.

Windows compatibility: ZIP caches are per verification run; cached archives are closed on eviction and on exit, including errors. No source archive is modified.
