# cache-shopper

Replace fixed TTLs with a learned expiration model and cost-based choice.

A TTL is a deadline standing in for two questions a cache cannot answer: *has
this value probably changed?* and *can the origin afford to be asked?* Every
part of the standard fallback stack (soft TTL, hard TTL, stale-while-revalidate,
stale-if-error, XFetch, jitter, circuit breaker) is a patch over one of the two,
and each patch leaks somewhere: at the expiry cliff, at recovery, or by masking
the outage it is covering.

Shopper caching answers both questions directly and deletes every timer.

1. **A survival model instead of a deadline.** A small network, trained
   continuously on the cache's own refresh outcomes, gives each entry
   P(changed) from its age, its origin-attested last-modified time, its observed
   change history, its class and the time of day. No labels are needed: every
   refresh is an experiment whose outcome is free.
2. **A price instead of a circuit breaker.** The origin publishes one number, a
   congestion price, that rises fast on failures, steers toward a utilisation
   target, and decays slowly. Every node in the fleet reads the same price.
3. **A purchase instead of a refresh rule.** A refresh is bought when the wrong
   responses it would prevent, P(changed) × (1 + request rate × expected refresh
   interval), exceed the price. The highest-value purchases go first through a
   fixed-width lane.
4. **A confidence ceiling instead of a grace window.** A value is served only
   while P(changed) is below a per-class ceiling. Nothing expires by clock.

The idea is borrowed from insurance. An insurer does not give every policy the
same term; it prices each one from a hazard curve and a capital constraint. The
cache does the same with each key.

The full design, including what replaces what and the open problems, is in
[docs/smarter-caching-proposal.pdf](docs/smarter-caching-proposal.pdf).

![How a request moves through shopper caching](docs/shopper-caching.svg)

## Layout

```
shopper/   the library
  table.py         array-backed entry store with per-key change history
  features.py      feature vector for the survival model
  model.py         online MLP hazard model (scikit-learn, partial_fit)
  price.py         the origin's congestion price controller
  cache.py         the per-request decision, lane, exploration, observability
sim/               the simulation
  world.py         3,000 Zipf keys, three change classes, Weibull inter-change times
  origin.py        one capacity, superlinear collapse, decaying backlog, an outage window
  ttl_stack.py     the baseline: soft/hard TTL, SWR, SIE, XFetch, jitter, circuit breaker
  oracle.py        P(changed) from the true hazard: the ceiling a perfect model could reach
  run.py           runs a policy through a scenario and scores every response
  cli.py           shopper-sim entry point
reports/           tables and charts from the runs below
tests/             unit tests for the library
```

## Run it

```bash
uv sync
uv run shopper-sim            # six-hour scenario, 40-minute outage at 2 h  (~30 s)
uv run shopper-sim --quick    # three-hour scenario, outage at 1 h
uv run shopper-sim --sweep    # two-hour steady-state Pareto sweep, no outage
uv run pytest
```

Outputs land in `reports/`: `full_results.txt`, `sweep_results.txt`,
`timeseries.csv` and four SVG charts.

## Use the library

```python
from shopper import CacheConfig, FetchResult, PriceController, ShopperCache, SurvivalModel

class MyOrigin:
    def fetch(self, keys, now) -> list[FetchResult]:
        # one FetchResult per key: FetchResult(ok, value, version, last_modified)
        ...

def class_of(key) -> int:
    return 0  # 0 = volatile, 1 = normal, 2 = static

model = SurvivalModel(n_classes=3, prior_mean_interval=[120, 1200, 21600])
price = PriceController(capacity=25, target=0.3)
cache = ShopperCache(
    MyOrigin(), model, price,
    n_classes=3, class_of=class_of,
    config=CacheConfig(ceilings=[0.80, 0.95, 0.995], lane_width=15),
)

cache.put(key, value, version, last_modified, now)    # optional warm fill
served = cache.serve(keys_requested_this_tick, now)   # one batch per tick
cache.end_tick(now)                                    # price update, model training
cache.invalidate(key)                                  # a write event: hazard jumps to 1

cache.staleness_estimate()            # the cache's own wrong-answer estimate, no ground truth
cache.confidence_runway(now, 600)     # req/s it expects to be unable to cover in 10 minutes
price.price                           # the one incident dial
```

`serve` returns one `Served` per key, with `status` set to `"hit"`, `"fresh"` or
`"error"`.

The decision, per request:

```
p     = model's P(changed) for the entry (1.0 if invalidated)
value = p * (1 + rate * refresh_interval)
xi    = lognormal(sigma=0.3)
if no entry:            fetch synchronously (a miss is never price-gated)
elif value > price*xi:  buy a refresh; wait for it only if p >= 0.9 and the origin is up
if p < ceiling[class]:  serve the entry
else:                   error
```

## Results, six-hour run

One cache in front of one origin. 3,000 Zipf-popular keys in three change
classes (volatile, mean change interval 2 min; normal, 20 min; static, 6 h),
per-key rates spread log-normally (sigma 1.0) inside each class, Weibull
inter-change times (shape 1.6). Requests arrive at 100 per second. The origin
sustains 25 requests per second and collapses superlinearly above that, with a
backlog that decays over about ten seconds. It is fully down for 40 minutes
starting at the two-hour mark. Both caches start warm.

Four policies run on identical random streams:

- `ttl_30m`: soft TTL 30 s / 5 min / 1 h per class, 30 min grace, SWR, SIE,
  single-flight, XFetch, jitter, circuit breaker (20-call window, 50 percent
  threshold, 30 s open, 5 probes).
- `ttl_180m`: the same with a 3-hour grace, so no cliff inside the outage.
- `shopper`: the design above, a two-layer MLP (32 × 32) trained online every
  30 s through scikit-learn's `partial_fit`.
- `oracle`: the same policy with P(changed) computed from each key's true
  Weibull hazard and its attested last-modified time.

`correct` is the share of requests answered with the current value; `wrong`
the share answered with a changed value; `error` the share answered with
nothing.

```
Phase     Policy    correct %  wrong %  error %  origin req/s  peak req/s
--------  --------  ---------  -------  -------  ------------  ----------
steady    ttl_30m   72.2       27.8     0.0      9.4           24        
          ttl_180m  72.1       27.9     0.0      9.4           24        
          shopper   83.9       12.6     3.4      7.5           18        
          oracle    85.6       9.5      4.9      7.5           19        
outage    ttl_30m   38.8       47.1     14.1     0.2           11        
          ttl_180m  39.3       60.7     0.0      0.2           10        
          shopper   40.1       35.1     24.8     1.0           6         
          oracle    40.1       16.1     43.7     1.0           8         
recovery  ttl_30m   35.3       28.8     35.9     0.7           87        
          ttl_180m  43.5       56.5     0.0      0.8           70        
          shopper   82.8       12.3     4.9      7.4           19        
          oracle    83.7       9.3      7.1      7.4           17        
late      ttl_30m   30.7       38.2     31.1     0.8           73        
          ttl_180m  37.7       57.1     5.2      0.8           75        
          shopper   85.3       9.9      4.8      7.5           18        
          oracle    86.1       9.2      4.7      7.5           18
```

![Origin requests per second](reports/origin_rps.svg)
![Share of stale responses](reports/stale_share.svg)
![Share of error responses](reports/error_share.svg)
![Shared origin price](reports/price.svg)

Reading the table:

- **Steady state.** At lower origin load, the learned model cuts the
  wrong-answer rate by more than half. The oracle shows another quarter is
  available to a better model.
- **Outage.** The 30-minute grace hits its cliff inside the 40-minute outage
  and errors climb. The 3-hour grace serves 61 percent wrong answers because it
  has no idea which entries are still good. The shopper cache serves the most
  correct answers of the three and sends one request per second to the dead
  origin (the exploration probes), against peaks of 11 from the TTL stack's
  breaker cycling. The oracle converts wrong answers into errors at the same
  correct rate: the ceiling doing its job with a sharper model.
- **Recovery.** This is the result that matters. When the origin returns, the
  TTL stack's expired entries turn every request into a miss, the herd exceeds
  capacity, the origin collapses, failed refreshes store nothing, and the
  breaker loop holds for the remaining three hours with no operator
  intervention. The shopper cache never expired anything, so there is no miss
  storm; the price ramps down, the lane admits 15 refreshes per second ordered
  by value, and the cache is back to steady state within the hour at a peak of
  19 requests per second.

## Results, steady-state sweep (no outage, 2 h)

Each policy is run at several operating points so the comparison is at equal
origin load.

```
Operating point        wrong %  error %  origin req/s
---------------------  -------  -------  ------------
ttl, soft x 2          44.3     0.0      6.3
shopper, target 0.2  16.7     5.0      5.0
ttl, soft x 1          27.8     0.0      9.4
shopper, target 0.3  12.6     3.4      7.5
oracle, target 0.3     9.5      4.9      7.5
ttl, soft x 0.5        31.6     33.3     0.7
shopper, target 0.5  7.1      1.6      12.5
ttl, soft x 0.25       29.3     37.2     0.7
```

At each matched load the learned model answers roughly half as many requests
wrongly or not at all as the TTL stack. The TTL stack at soft × 0.5 and × 0.25
pushed its own refresh load past origin capacity at warm-up and never
recovered, which is the same loop as the recovery phase above.

## What the simulation does not show

- One node, not a fleet. Fleet-shared pricing is argued, not measured.
- A synthetic workload with Weibull change processes. Real change processes
  have regime shifts (deploys, campaigns) that the model will underpredict
  until retrained; the exploration budget and write-event jumps are the
  mitigations, and they are not tested here.
- A two-layer MLP via scikit-learn, trained every 30 seconds. A sequence model
  over the gap history, trained every few minutes on a production trace, is the
  intended production form.
- The confidence ceilings trade wrong answers for errors. Whether an error is
  better than a probably-wrong answer is a per-class product decision.
- The origin model is one capacity and one collapse rule. It is harsher on
  herds than a real origin with autoscaling and gentler than one with lock
  contention.
- The anomaly head (probation promotion) and multi-tier pass-through are
  designed in the proposal, not simulated.
- The world's class shares and Zipf exponent are not fixed by the proposal, so
  absolute percentages here differ from the proposal's tables. The baseline
  here churns harder (28 percent wrong at steady state against 14 percent in
  the proposal); the relative results are the same in every phase.

## Rollout

1. **Shadow.** Compute P(changed) and the price alongside the existing TTL
   stack. Every existing refresh already supplies labels, so calibration can be
   measured before any decision changes.
2. **Refresh only.** Let the price and the purchase rule drive background
   refresh while the TTL stack keeps deciding what to serve. This alone removes
   the recovery stampede.
3. **Serve.** Replace the hard TTL with the ceiling, class by class, static
   classes first.

## License

MIT
