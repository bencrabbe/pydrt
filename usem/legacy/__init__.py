"""usem: free-word-order categorial parsing over typed λ-terms.

An experiment next to slc's directional AB grammar: words combine by
function application on *sets* of words instead of adjacent spans, with
Hepple's (1996) first-order compilation for higher-order types such as
quantifiers. See usem/README.md.
"""
from .ftypes import Atom, Arrow, parse_type, compile_type, Counter
from .lexicon import Fragment, Entry, parse_fragment, load_fragment
from .chart import parse, Reading, NoParse, Chart, tokenize
