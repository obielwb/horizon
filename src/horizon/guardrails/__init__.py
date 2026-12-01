"""Code-side checks on agent output.

``grounding`` verifies quotes against retrieved text, ``resolve`` merges
duplicate companies, and ``tasks`` applies both (plus the rules that belong in
code, such as the acceptance rule) as CrewAI task guardrails.
"""
