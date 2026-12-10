"""One normalized observation, projected to each observability sink.

The pipeline captures a request once, the collector turns that capture into an
immutable :class:`~llm_proxy.observability.observation.model.RequestObservation`,
and each sink receives only what its policy allows. The public entry points are the
modules rather than re-exports, because they form a pipeline with an order worth
seeing: ``collector`` → ``policy`` / ``projection`` → ``bus`` → ``sinks``, with
``database`` composing the two stores' bus for the endpoint lifecycle (ADR-0044).
"""
