"""MOMO: several models' frozen adapters searching one merged PUCT pool, asynchronously.

pool.py    merged pool of the block's step-12 trees; PUCT with a per-state job cap; commit; snapshot save/load
select.py  hierarchical Thompson sampling over adapters (own-model vs other-model parent records)
runner.py  async scheduler: parents -> adapter -> per-model queue -> expand -> commit; budget, refunds, checkpoints
backends.py the Expander interface (generate + grade one job) and the farm / Tinker backends
ingress.py  per farm adapter: committed-adapter check + one refcounted borrowing phase on its ingress
cli.py      block spec -> pool, selector, expanders, process environment; run / resume / dry run / validate
"""
