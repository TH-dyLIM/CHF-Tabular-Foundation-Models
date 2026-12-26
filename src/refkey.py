"""One key per publication for the cluster bootstrap. The raw reference strings of the multi-fluid database are not usable as keys: the OECD/NEA and JAERI strings contain a test number,
and the 282 shifted rows contain the CHF value and a temperature, so most strings are unique (666 strings in the held-out set)."""
import pandas as pd
def key(d):
    s = d.source_dataset.astype(str); r = d.Reference.astype(str)
    n = r.str.replace(r"^[\s\d.\-]*(?=\*|[A-Za-z])", "", regex=True).str.replace(r"[_\s]+", " ", regex=True).str.strip(" *").str.replace(r";.*$| h$", "", regex=True)      # NRC: report or paper (and table for Becker 1965)
    o = "OECD " + r.str.split(" - ").str[1].fillna("")                                  # OECD/NEA benchmark: experimenter, uniform and non-uniform heating together
    k = pd.Series(s.values, index=d.index)                                              # every other set is one publication
    k[s.str.startswith("NRC")] = "NRC " + n[s.str.startswith("NRC")]; k[s.str.startswith("OECD")] = o[s.str.startswith("OECD")]; m = s.str.startswith("Zhao"); k[m] = r[m]; m = s.str.startswith("PinFin"); k[m] = r[m].str.strip()
    return k
