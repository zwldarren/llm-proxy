"""Label flywheel: turn served traffic into routing-training labels.

Offline stages, each a subcommand of ``python -m llm_proxy.routing.flywheel``:
``sample`` collects candidate prompts into a prompts JSONL; ``label`` generates
one answer per tier-role model and pairwise-judges the role pairs with
position swap, the resolved preference chain being the complexity label;
``train`` fits the averaged perceptron and writes the hot-swap artifact only
when it beats the shipped model, also re-fitting the Platt temperature on the
same holdout. Labels are cost-quality, not benchmark difficulty: a label says
"serving with the cheaper role lost nothing measurable" (LLMRouterBench); an
eval corpus's authored tier stays available as a diagnostic.
"""

from llm_proxy.routing.flywheel.store import LabelRecord, LabelStore

__all__ = ["LabelRecord", "LabelStore"]
