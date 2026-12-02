"""A System One decision-model harness for Neural MMO.

A decision model answers typed questions; it does not generate text. The
package is split so the fast test lane stays free of nmmo, torch and the
network:

- ``perception``: observation dataclasses, the JSON ``state`` and a prose view (pure).
- ``actions``: legal-action enumeration and action assembly (pure).
- ``questions``: builds the question battery from the legal menu, and composes
  the answers back into an action (pure).
- ``systemone``: stdlib HTTP client for TypeSafe's ``/v1/systemone``.
- ``plans``, ``paths``, ``runner``: the plan menu, walking in view, and carrying a plan out (pure).
- ``policy``: Jev chooses a plan when something changes; the runner follows it between.
- ``frame``: the JSON frames the live debug view displays (pure).
- ``debug_view``: loopback HTTP server and self-contained page for watching a
  live episode with its prompt, answer and latency.
- ``constants``: nmmo facts as plain constants, pinned against nmmo by tests (pure).
- ``adapter``, ``env`` and ``combat``: the nmmo boundary; keep them out of the fast
  lane. ``combat`` previews a hit's damage without dealing it.
"""
