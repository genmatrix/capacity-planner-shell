"""Desktop editor (PySide6) — the second front end on the shared plan.

Same scenarios/ files, locks, versions and numbers as the Streamlit app: all of
that comes from engine.py and collab.py. See DESKTOP_APP_PLAN.md.

`session.py` has no Qt in it (so it can be checked headlessly and reused);
the widgets live in the other modules.
"""
