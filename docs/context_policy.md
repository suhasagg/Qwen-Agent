# Adaptive context budgeting (experimental)

Instantiate `ContextAwareAssistant(..., context_policy=ContextPolicy(16000, reserved_tokens=2000))`.
The policy applies after Assistant's knowledge retrieval, preserving the merged system message and
latest user turn. Older turns are selected as units, with optional task priority and text-only
summary callbacks. Tool schemas are separately counted; a history cap is optional. Metrics
are delivered through `context_metrics_callback`. The caller should set a conservative reserve and
supply a provider-specific estimator if available. Counts are estimates, not a guarantee of
the provider's final token count; the model's native validation/truncation still applies.
Retrieved knowledge embedded in the system message is not independently compressed or budgeted.
If mandatory context cannot fit, the policy raises ContextBudgetExceeded instead of silently
removing it. No changes to existing default agent behavior.
