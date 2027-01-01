<!-- groq openai/gpt-oss-120b status=200 latency=2.71s -->

VERDICT FIX-FIRST

1. **runner/proposals/recover.py:~260** – When a proposal has no own records (i.e., `mine` is empty), `N = len(scores)` becomes 0. The code then computes `mean` with `sum(scores) / N`, raising a `ZeroDivisionError`. The exception is caught and the record is marked `"failed"` instead of the intended `"unverified"` status.  
   *Concrete case:* An original run that only contains baseline records (e.g., `{"majority-n2.json": …}`) and a matching replay. The verification should return status `"unverified"` but crashes or returns `"failed"` due to division by zero.
