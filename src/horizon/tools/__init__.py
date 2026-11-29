"""What the agents can do in the world: search the web and read pages.

``web_search`` and ``fetch_page`` are the CrewAI tools; they wrap the async
providers (``tavily``, ``fetcher``, or the in-memory fakes) and record every
text they return, so the guardrails can check quotes against it. This package
deliberately imports nothing heavy, so the providers can be used without CrewAI.
"""
