# suggestaws: Smart Search Suggestions

This README is for backend engineers who will build the suggestion service (System B) on top of this package (System A). It explains:

- how the clustering mechanism works, from an upload to the chips the UI shows;
- exactly how System B and `suggestaws` talk to each other: what to send, what comes back, and what to do with each error;
- what `suggestaws` does inside, so nothing about the AWS side is a black box.

The source of truth is the design doc *Smart Search Suggestions: Clustering & Tracking Design* (`Smart Search Suggestions Clustering & Tracking Design.pdf`, 25 Nov 2026). References like "doc §6.4" point to its sections. Every number below (thresholds, bars, defaults) comes from that doc and was validated on a 909-photo replay.

> **Status.** System A (this package) is implemented and tested, including against real AWS. System B is **not built yet**. The System B sections describe what it must do according to the design doc. Where the doc leaves a gap, the README says so in [§14 Open questions](#14-open-questions).

## Contents

1. [The feature in one page](#1-the-feature-in-one-page)
2. [Who does what: System A vs System B](#2-who-does-what-system-a-vs-system-b)
3. [One cycle, end to end](#3-one-cycle-end-to-end)
4. [When a cycle runs: the scheduler](#4-when-a-cycle-runs-the-scheduler)
5. [Clustering](#5-clustering)
6. [Tracking clusters between cycles](#6-tracking-clusters-between-cycles)
7. [The label check](#7-the-label-check)
8. [Chip assembly](#8-chip-assembly)
9. [The labelling session: how B calls `suggestaws`](#9-the-labelling-session-how-b-calls-suggestaws)
10. [`suggestaws` API reference](#10-suggestaws-api-reference)
11. [Errors, retries and timeouts](#11-errors-retries-and-timeouts)
12. [Data model, constants and cost](#12-data-model-constants-and-cost)
13. [Edge cases](#13-edge-cases)
14. [Open questions](#14-open-questions)
15. [Commands and tests](#15-commands-and-tests)

---

## 1. The feature in one page

An album shows up to **5 clickable search terms ("chips")** of 2–3 words, such as `drum circle` or `registration desk`. Each chip names one of the album's largest groups of visually similar photos. Clicking a chip runs that term as a search.

How it works, in one paragraph:

> Every photo already has a 1024-d Nova image embedding, stored at upload. When the album has grown enough, a **cycle** runs. B **clusters** all the album's photo vectors with k-means and **matches** the new clusters to last cycle's clusters, so they keep stable IDs (`C01`, `C02` …). Each cluster's **stored term** is re-checked for free by searching the album with the term's stored vector. Only clusters that are in the top 5 **and** have no valid term are sent to AWS: Nova 2 Lite proposes terms, Bedrock Guardrails screens them, and Nova embeds the allowed ones. B then checks each new term by searching the album with it, keeps the first one that finds its own photos, and stores everything in one transaction.

What this design buys: terms stay stable as the album grows, and AWS is called only when something genuinely new needs a name. On the 909-photo replay:

| | Tracking (this design) | Full regeneration every cycle |
|---|---|---|
| Total cost, 4 cycles | **$0.0065** | $0.0191 |
| Nova 2 Lite calls | 3 | 4 |
| New chip terms in cycles 2, 3, 4 | 1, 2, **0** | 3, 4, 4 |
| Cost of the last cycle | **$0** (no AWS call) | $0.0049 |

### Glossary

| Term | Meaning |
|---|---|
| Album | One folder or event; suggestions are generated per album |
| Photo vector | The photo's 1024-d Nova image embedding, unit-normalised by B |
| Cluster | A group of visually similar photos found by k-means. It has a stable ID such as `C09` that is never reused |
| Centroid | Unit-normalised mean of a cluster's photo vectors |
| Label / term | The 2–3 word search term attached to a cluster, stored **with its text vector** |
| Chip | One suggestion in the UI: a named **host** cluster plus any clusters **absorbed** into it |
| Absorb | Attaching an unnamed cluster to an existing chip because that chip's term already covers it |
| Cycle | One run of clustering, tracking and labelling for one album |
| Drift | `1 − cosine(current centroid, centroid when the term was assigned)` |
| own / coherence | The two scores of the label check ([§7](#7-the-label-check)) |
| Unnameable | A cluster no proposed term could pass. It isn't offered to Nova again until it grows 1.5× |
| Group | What `suggestaws` calls a cluster inside one request. It is numbered 1..m by position and **never carries a cluster ID** |

---

## 2. Who does what: System A vs System B

```mermaid
flowchart LR
    subgraph B["System B: suggestion service (owns the DB)"]
        direction TB
        SCH["Scheduler<br/>thresholds, quiet, timer, final check"]
        CL["Clustering<br/>seeded k-means on photo vectors"]
        TR["Tracking<br/>match to old IDs, drift"]
        LC["Label check<br/>own / coherence, two bars"]
        CH["Chip assembly<br/>rank, absorb, labelling session"]
        DB[("Postgres + pgvector<br/>clusters, members, labels,<br/>chips, cycle log")]
        SCH --> CL --> TR --> LC --> CH
        CH --> DB
    end
    subgraph A["System A: suggestaws (this package, stateless)"]
        direction TB
        PT["ProposeTerms"]
        SC["Screen"]
        ET["EmbedText / EmbedTexts"]
    end
    subgraph AWS["Amazon Bedrock (us-east-1)"]
        LITE["Nova 2 Lite<br/>Converse"]
        GR["Guardrail<br/>ApplyGuardrail"]
        EMB["Nova Multimodal Embeddings<br/>InvokeModel"]
    end
    CH -- "only for top-5 clusters<br/>without a valid term" --> PT
    CH --> SC
    CH --> ET
    PT --> LITE
    SC --> GR
    ET --> EMB
    UI["App / UI"] -- "reads chips" --> DB
```

The split is strict:

| Concern | System A (`suggestaws`) | System B (suggestion service) |
|---|---|---|
| Nova 2 Lite | Builds the Converse request (prompt, images, forced tool call), parses the tool output, reports tokens | Decides **which** clusters to send, **which photos** represent them, and the avoid lists |
| Guardrail | Calls ApplyGuardrail, batches terms, splits blocked batches, returns reasons | Treats blocked terms as rejected and adds them to the avoid list |
| Text embedding | Embeds a term with purpose `IMAGE_RETRIEVAL` and returns the **raw** vector | Normalises the vector, stores it with the label, reuses it every cycle |
| Retries | **Transport only**: throttling, 5xx, timeouts, with backoff | **Business retries**: re-asking Nova for clusters whose terms were blocked (up to 5) |
| Term rules | None: returns Nova's raw strings | Normalises (lowercase, 2–3 words), de-duplicates, checks terms against photos |
| Clustering, tracking, chips | None | All of it |
| Scheduling, storage | None | All of it |
| Cost | Returns usage per call | Sums usage per cycle and stores it |

**Two rules that keep the split clean:**

1. **A never sees cluster IDs.** B sends "group 1, group 2 …" and maps the numbers back to its own cluster IDs.
2. **B never builds an AWS request or parses an AWS response.** If B is written in Go, it imports this package and depends on the `suggestaws.Client` interface, so its tests can use a fake. If B is not in Go, wrap this package in a thin internal HTTP or gRPC endpoint that exposes exactly the three operations with the same shapes ([§10](#10-suggestaws-api-reference)).

---

## 3. One cycle, end to end

This is the whole mechanism in one diagram. Steps 1–6 happen continuously as photos arrive. Steps 7 onwards are one cycle for one album.

```mermaid
sequenceDiagram
    autonumber
    participant IDX as Photo indexer
    participant SCH as Scheduler sweeper (B)
    participant CYC as Cycle worker (B)
    participant DB as Postgres (B)
    participant PKG as suggestaws (A)
    participant BR as Amazon Bedrock
    participant UI as App / UI

    IDX->>DB: photo got its image embedding
    DB->>DB: photo_count++, last_upload_at = now
    Note over DB: if count ≥ next_threshold and threshold_hit_at is empty, set threshold_hit_at = now
    loop every 30–60 s
        SCH->>DB: find due albums (quiet 10 min, timer 30 min, final check 120 min)
    end
    SCH->>CYC: enqueue cycle(album, trigger)
    CYC->>DB: take per-album lock (running flag, row lock or advisory lock)
    alt album already has a running cycle
        CYC-->>SCH: skip, a later sweep picks it up again
    else lock taken
        CYC->>DB: snapshot: photos that have a vector now, alive and retired clusters, last members, labels, absorptions
        Note over CYC: Local stages, no AWS call (about 20 ms for 909 photos)
        CYC->>CYC: cluster: seeded k-means (§5)
        CYC->>CYC: track: match clusters to old IDs, drift (§6)
        CYC->>CYC: rank, restore saved absorptions, re-check stored terms (§7, §8)
        CYC->>CYC: pre-call absorb, take the top 5 chips by size (§8)
        opt a top-5 cluster has no valid term
            CYC->>PKG: labelling session (§9)
            PKG->>BR: Converse, then ApplyGuardrail, then InvokeModel
            BR-->>PKG: raw terms, verdicts, vectors
            PKG-->>CYC: terms by group number, allowed and blocked, vectors, usage
            CYC->>CYC: check each term against the photos, duplicate check, absorb rules B–D
        end
        alt every stage succeeded
            CYC->>DB: ONE transaction: clusters, members, labels, absorptions, chips, cycle log, usage
        else any error or the 300 s deadline
            CYC->>DB: roll back and log the failed cycle (the previous chips stay served)
        end
        CYC->>DB: release the lock (always, in a finally)
    end
    UI->>DB: read suggest_chip for the album
```

Three things to take from this diagram:

- **Clustering and tracking are local and cheap.** They only use vectors already in the DB.
- **AWS is called only from chip assembly**, and only for top-5 clusters without a valid term. A cycle where every top-5 cluster still has a passing term makes **zero** AWS calls.
- **All-or-nothing writes.** If anything fails, nothing is written and the UI keeps the previous chips.

---

## 4. When a cycle runs: the scheduler

*Doc §5.* "Photo count" means photos that **already have an image embedding**.

**Thresholds:** 100, 300, 700, 1,500, then every +1,600 (3,100, 4,700 …).

**Rules:**

1. **On each indexed photo:** increment the count and set `last_upload_at = now`. If the count reaches `next_threshold` and `threshold_hit_at` is empty, set `threshold_hit_at = now`.
2. **Crossing another threshold** while `threshold_hit_at` is set does **not** reset the timer. All thresholds crossed before the cycle runs are handled by one cycle.
3. **A pending cycle fires** when the album has been quiet for 10 minutes (`now − last_upload_at ≥ 10 min`, trigger `quiet_10m`) or 30 minutes have passed since the threshold (`now − threshold_hit_at ≥ 30 min`, trigger `timer_30m`), whichever comes first.
4. **After a threshold cycle:** clear `threshold_hit_at`, store `photo_count_at_last_cycle`, and set `next_threshold` to the first threshold above the current count, skipping any already passed.
5. **Final check:** when no threshold cycle is pending, the count has grown since the last cycle, and the album has been quiet for 120 minutes, run a cycle (trigger `final_120m`). It does **not** change `next_threshold`.
6. Albums under 100 photos get their first suggestions from the final check. Albums under 5 photos get none.

```mermaid
flowchart TD
    SW["Sweeper tick (every 30–60 s), for each album"] --> P{"threshold_hit_at set?"}
    P -- yes --> Q{"quiet ≥ 10 min<br/>or ≥ 30 min since threshold_hit_at?"}
    Q -- yes --> RUN["enqueue cycle (quiet_10m or timer_30m)<br/>afterwards: clear threshold_hit_at,<br/>next_threshold = first threshold above count"]
    Q -- no --> WAIT["not due yet"]
    P -- no --> F{"count grew since last cycle<br/>and quiet ≥ 120 min?"}
    F -- yes --> FINAL["enqueue cycle (final_120m)<br/>next_threshold unchanged"]
    F -- no --> WAIT
```

**Implementation.** Keep the state in `suggest_album_state`. A sweeper every 30–60 s finds due albums with one query and enqueues one cycle per album. Delayed jobs re-armed on each upload also work. A cycle that finds `running` already set is skipped, and the sweeper picks the album up again later.

**Snapshot rule.** A cycle works only on photos that had a vector when it started. Photos indexed during the cycle count towards the next one.

Validated examples (doc §5):

| Upload pattern | Cycles fired |
|---|---|
| 1,200 photos in one go | One cycle after 10 quiet minutes, with 1,200 photos (thresholds 100, 300 and 700 in one cycle). Next threshold 1,500 |
| Reaches 100 at 10:00, 300 at 10:10, 700 at 10:20, uploads continue | One cycle at 10:30 (`timer_30m` from 10:00, not reset at 10:10 or 10:20) |
| Cycle at 300, uploads stop at 550, resume hours later to 720 | Final check at 550 after 120 quiet minutes (next threshold stays 700), then a cycle after 700 is crossed |
| 909-photo replay (four upload sessions) | 115 (`quiet_10m`), 360 (`quiet_10m`), 727 (`timer_30m`, uploads still running), 909 (`final_120m`) |

---

## 5. Clustering

*Doc §6.* Every cycle re-clusters **all** the album's photos with k-means, starting from last cycle's centroids, so existing groups land where they were. It takes about 10–60 ms for 909 photos and makes no AWS call.

### 5.1 Inputs

- `X`: one row per photo, the 1024-d Nova image embedding **normalised to unit length**. Cosine similarity is then a dot product, and euclidean k-means on unit vectors groups by cosine.
- **Photo order must be stable** (for example sorted by photo ID), so runs are reproducible.

### 5.2 Number of clusters and minimum size

```text
min_cluster = SUGGEST_MIN_CLUSTER_SIZE             (default 5)
min_size    = max(min_cluster, 0.02 × n)           clusters smaller than this are never named or ranked
k           = clamp(round(sqrt(n / 2)), 2, 12)
k           = max(1, min(k, floor(n / min_cluster)))
```

| Photos `n` | `k` | `min_size` |
|---|---|---|
| 9 | 1 | 5 |
| 24 | 3 | 5 |
| 115 | 8 | 5 |
| 360 | 12 | 7.2 |
| 909 | 12 | 18.2 |
| 2,000 | 12 | 40 |

The `n / min_cluster` cap stops tiny albums being cut into clusters too small to name: 9 photos become one cluster, not 5 + 4. Clusters below `min_size` are still **tracked** (they keep IDs and members), but they never get a term or a chip.

### 5.3 First cycle: fresh k-means

When the album has no alive clusters: k-means++ initialisation, 10 restarts, keep the lowest inertia, fixed random seed 0.

### 5.4 Later cycles: seeded k-means

```mermaid
flowchart TD
    S1["Alive clusters sorted by size, largest first"] --> S2["Their stored centroids are the first min(alive, k) seeds<br/>(the smallest extra clusters are not seeded)"]
    S2 --> S3{"fewer than k seeds?"}
    S3 -- yes --> S4["D² sampling (seed 0): for each photo d = 1 − max cosine to any seed,<br/>pick a photo with probability ∝ d², repeat until k seeds"]
    S3 -- no --> S5
    S4 --> S5["One k-means run from those seeds (n_init = 1)<br/>Lloyd, up to 300 iterations, stop when centroids move < 1e-4"]
    S5 --> S6{"k > 2 and some cluster has < 2 photos?<br/>(MIN_SEEDED_SIZE)"}
    S6 -- yes --> S7["drop those centres, k = centres left, rerun from them"]
    S7 --> S5
    S6 -- no --> S8["hand the clusters to matching (§6)"]
```

Why seeding works: old centroids pull old photos back into "their" clusters, and new kinds of photos sit far from every old centroid, so D² sampling picks them as the new seeds. In the replay, the "drop near-empty seeds" step fired once (cycle 2: 12 → 11 clusters).

After matching, each cluster's centroid is the unit-normalised mean of its members.

**Go note:** no library is needed. Lloyd's algorithm on `n × 1024` float32 is about `n × k × 1024` multiply-adds per iteration, roughly 25 million for 2,000 photos, which is well under a second. gonum works if you prefer a library.

### 5.5 Representative photos

When a cluster has to be sent to Nova 2 Lite, B picks its **4 members with the highest cosine to the centroid** (the most typical photos), resizes them to **384 px on the long side** and encodes them as **JPEG**. Each costs about 250 input tokens. Cache the resized bytes per photo, because they are reused across cycles.

---

## 6. Tracking clusters between cycles

*Doc §7.* New clusters are matched to old cluster IDs **by the photos they share, not by centroid distance**. Centroids move as photos are added, but old photos mostly stay in the same cluster. Matching takes about 2 ms.

### 6.1 Overlap ratios

Only photos that existed in the previous cycle **and still exist** count (`prev`). New photos have no history, and deleted photos must not lower the ratios.

```text
O.members        = last cycle's members of old cluster O, restricted to photos still present
inter(O, N)      = |O.members ∩ N.members|
retention R(O,N) = inter / |O.members|          how much of the old cluster ended up in N
origin    P(O,N) = inter / |N.members ∩ prev|   how much of N's old photos came from O
new_share(N)     = 1 − |N.members ∩ prev| / |N.members|
```

Both ratios are needed:

- **When a small cluster falls into a big one**, retention is 1.0, yet the new cluster is mostly something else. That is a merge, not a continuation.
- **When a cluster splits in two**, origin is high for both halves, and only one half is the heir.

### 6.2 Matching algorithm

```mermaid
flowchart TD
    M0["New clusters from k-means"] --> M1["Main pairing: one-to-one assignment (Hungarian)<br/>maximising R × P over old × new"]
    M1 --> M2{"assigned pair with<br/>R ≥ 0.5 and P ≥ 0.5?"}
    M2 -- yes --> CONT["CONTINUE<br/>new cluster takes the old ID"]
    M2 -- no --> L["Leftover new cluster N<br/>O* = old cluster with the highest P(O, N)"]
    L --> L1{"new_share(N) ≥ 0.7<br/>or P(O*, N) < 0.3?"}
    L1 -- no --> L2{"O* has no heir yet<br/>and R(O*, N) ≥ 0.25?"}
    L2 -- yes --> WEAK["WEAK CONTINUE<br/>N takes O*'s ID"]
    L2 -- no --> L3{"R(O*, N) ≥ 0.25?"}
    L3 -- yes --> SPLIT["SPLIT<br/>new ID, parent = O*"]
    L3 -- no --> RV
    L1 -- yes --> RV{"cosine of N's centroid to the best<br/>retired cluster that has a label ≥ 0.9?"}
    RV -- yes --> REV["REVIVE<br/>old ID and label come back"]
    RV -- no --> BIRTH["BIRTH<br/>new ID"]
```

**Old clusters with no heir become `retired`.** Log it as `merge into X` when some assigned new cluster X has `P(O, X) ≥ 0.3`, otherwise as `retire`. Retired clusters keep their label and centroid, so they can be revived later.

**Last step:** for every cluster now alive, set members, size and centroid (unit-normalised mean), and store the members in `suggest_cluster_member`.

**What a continuing cluster keeps:** its ID, its label (term, term vector, labelled centroid), `unnameable_at_size`, `absorbed_into` with its baseline, and its parent. A split child starts with no label but remembers its parent, which matters for absorb rule C ([§8.2](#82-absorb-rules)).

**Events seen in the 909-photo replay:**

| Cycle | Photos | Events |
|---|---|---|
| 1 | 115 | 8 births (fresh k-means, k = 8) |
| 2 | 360 | 7 continue (C01 R 0.86 / P 0.90 …); C03 merged into C06; 4 births including C09 (91 photos, 92% new); 1 near-empty seed dropped |
| 3 | 727 | 8 continue, 2 weak continue (C04 R 0.39 / P 0.69); split C09 → C13 (R 0.43); C12 retired; 1 birth |
| 4 | 909 | continue; C02 merged into C01; 1 birth (C15, 87% new) |

### 6.3 Centroid drift

When a cluster gets a term, store its centroid at that moment (`labelled_centroid`). Every cycle:

```text
drift = 1 − cosine(current centroid, labelled_centroid)
```

- **Drift never causes a relabel by itself.** It is logged and flagged above 0.15 (`DRIFT_FLAG`) for monitoring. A cluster can move and still match its term, and the label check decides.
- **Drift guards saved absorptions.** A saved absorption stores the absorbed cluster's centroid and size at the time of the decision. It is reopened when that cluster drifts more than 0.15 or grows 1.5× ([§8](#8-chip-assembly)).

Replay values by cycle 4: `drum circle` (C05) 0.001, `main stage talks` (C09, after its split) 0.056, `conference seating` (C04, the largest) 0.111.

---

## 7. The label check

*Doc §8.* A term is good when **searching the album for it returns mostly its own chip's photos**. The check reuses the term vector stored at labelling time, so re-checking every stored term each cycle costs nothing and takes about 1 ms. The same check, with a stricter bar, accepts new terms from Nova 2 Lite.

### 7.1 The check

```text
input: term vector v (unit length), chip = host cluster + clusters absorbed into it
k         = min(20, total photos in the chip's clusters)
top       = the k photos with the highest X · v
share(c)  = (photos of cluster c in top) / k
home      = clusters with share ≥ 0.20
own       = sum of share(c) for c in the chip         "does the term find this chip?"
coherence = sum of share(c) for c in home             "are the results focused, or scattered across the album?"
```

### 7.2 Two bars (hysteresis)

| Use | own | coherence |
|---|---|---|
| **Accept** a new term from Nova 2 Lite (host cluster only) | ≥ 0.30 | ≥ 0.60 |
| **Keep** a stored term (whole chip) | ≥ 0.20 | ≥ 0.50 |

The lower keep bar stops borderline terms flipping between cycles, which would cost a relabel each time. A stored term that falls below the keep bar loses its chip status for this cycle. Its cluster becomes a labelling candidate if it ranks in the top 5. **The label row is overwritten only when a new term passes.**

### 7.3 A worked example

This example is illustrative, not from the replay. A new term `drum circle` is checked for cluster C05 (60 photos). `k = 20`, and the 20 closest photos are 14 from C05, 4 from C07 and 2 from C02:

```text
share: C05 0.70, C07 0.20, C02 0.10
home      = {C05, C07}                  (share ≥ 0.20)
own       = 0.70                        (C05 is the chip)
coherence = 0.70 + 0.20 = 0.90
→ passes the accept bar (0.70 ≥ 0.30 and 0.90 ≥ 0.60)
```

A term whose top 20 are spread 3 / 3 / 3 / 3 / 2 … across many clusters has no home cluster at all, so its coherence is 0 and it fails, even if a few of those photos are its own.

### 7.4 Chip-level own

The photos of absorbed clusters count as the chip's own. Without this, the replay broke. `main stage talks` (C09) mostly found photos of C13, a cluster absorbed into its chip. Counted on C09 alone, own was 0.10 and the term was dropped, which cost an extra Nova call. Counted on C09 + C13, own was 0.20, the term was kept, and cycle 4 made no AWS call.

### 7.5 Duplicate check for new terms

After a new term passes, compare its top set with the top set of every named chip. If the Jaccard overlap is **above 0.40**, the new term duplicates that chip, so the cluster is **absorbed** into it instead of getting its own chip.

**Examples from the replay:**

| Cycle | Term | own | coherence | Result |
|---|---|---|---|---|
| 3 | main stage talks (C09) | 0.20 | 0.70 | Kept (it would not pass the accept bar as a new term) |
| 3 | conference seating (C04) | 0.15 | 0.85 | Dropped; drift 0.102 |
| 3 | seminar presentation (C10, new) | 0.70 | 0.90 | Accepted |
| 3 | panel discussion (C14, new) | 0.20 | 0.90 | Rejected: own too low |
| 4 | main stage talks (C09 + C13) | 0.20 | 0.65 | Kept at chip level |

---

## 8. Chip assembly

*Doc §9.* Chips are filled by size from clusters that already have a valid term, plus the clusters absorbed into them. **System A is called only for top-5 candidates that still have no term.** Everything before the labelling call is local.

### 8.1 Cycle algorithm

```mermaid
flowchart TD
    R["1. Rank: alive clusters with size ≥ min_size,<br/>largest first, ties by ID"] --> AB["2. Restore saved absorptions. Keep one only if the host is alive and ranked,<br/>drift since absorption ≤ 0.15 and size < 1.5× size at absorption.<br/>Otherwise clear it and log why"]
    AB --> K["3. Re-check stored terms (keep bar, chip-level own)<br/>passing hosts form named, each with its top-result set"]
    K --> RND["4. Fill round (at most 3)"]
    RND --> RA["a. Rule A: pre-call absorb"]
    RA --> SZ["b. Chip size = host size + absorbed sizes<br/>(named hosts and hosts waiting for a term alike)"]
    SZ --> CAND["c. Candidates = named hosts + unnamed, unabsorbed ranked clusters<br/>(skip unnameable ones that have not grown 1.5×)"]
    CAND --> TOP["d. Top 5 by chip size. need = the unnamed ones"]
    TOP --> NE{"need empty?"}
    NE -- yes --> FIN
    NE -- no --> LAB["e. Labelling session for need (§9)<br/>CALLS suggestaws"]
    LAB --> NOT["f. A host in need that got no term releases its absorbed clusters<br/>g. A cluster with no term but with safe terms that failed: try rules B, C, D"]
    NOT --> DUP["h. A cluster with a new term: duplicate check (§7.5)<br/>absorb into the duplicate chip, or add to named"]
    DUP --> MR{"another round left?"}
    MR -- yes --> RND
    MR -- no --> FIN["5. Finish: release absorptions whose host is not named.<br/>Chips = named hosts in the final top 5, by chip size.<br/>New absorptions save their baseline (centroid and size now).<br/>Kept absorptions keep their original baseline"]
    FIN --> TX["6. Persist clusters, members, labels, absorptions,<br/>chips and the cycle log in ONE transaction"]
```

Chip size counts every photo in the host and its absorbed clusters. For example, `main stage talks` = C09 (116) + C13 (112) = 228.

Kept absorptions keep their **original** baseline on purpose, so slow drift adds up across cycles and eventually reopens the absorption.

### 8.2 Absorb rules

| Rule | When | Condition | Result |
|---|---|---|---|
| **A. Pre-call** | Before asking Nova | For named chip Y's term, take the top `min(40, size of X + size of Y)` results. X's share ≥ 0.30, X + Y share ≥ 0.60, **and** `cosine(X centroid, Y centroid) ≥ 0.90` | X joins Y; no Nova call for X |
| **B. Joint label** | X failed labelling | One of X's failed terms has own ≥ 0.20 and coherence ≥ 0.80, X is a home cluster, and every other home cluster is unnamed and unabsorbed | X gets that term; the other home clusters join X |
| **C. Lineage** | X failed labelling | X is a split child and its parent is named | X joins its parent's chip |
| **D. Vote** | X failed labelling | Averaged over X's failed terms, the share of their top results that falls in one named chip Y is ≥ 0.50 | X joins Y |

Rule A's cosine guard matters. Without it, the replay absorbed a keynote cluster into `drum performance`, because that term happened to find some keynote photos (share 0.35, but centroid cosine only 0.48).

### 8.3 Unnameable clusters

A cluster that no term could pass is marked with its size (`unnameable_at_size`). It is skipped as a candidate until it grows to 1.5× that size, so Nova is not asked about the same unnameable group every cycle. In the replay, C06 (33 → 41 photos) was skipped in cycle 3, which saved a call.

### 8.4 Re-entry

A hidden cluster keeps its label. When it grows back into the top 5 and its stored term still passes the keep bar, it returns as a chip with **no AWS call**. This was tested by adding near-duplicate photos to hidden clusters with AWS disabled:

| Hidden cluster | Added photos | Result |
|---|---|---|
| drum circle (C05) | +95 | Same ID, term reused, chip #3, 0 AWS calls |
| speaker session (C10) | +33 | Same ID, term reused, chip #2, 0 AWS calls |
| listening session (C04) | +62 | Asked for a new term. Correct: its stored term only reached own 0.05 |

---

## 9. The labelling session: how B calls `suggestaws`

*Doc §9.2.* This is the **only** place B talks to AWS. One session labels the clusters in `need` (at most 5, largest first).

### 9.1 Sequence

```mermaid
sequenceDiagram
    autonumber
    participant SVC as Cycle worker (B)
    participant CLI as suggestaws.Client
    participant LITE as Nova 2 Lite (Converse)
    participant GR as Guardrail (ApplyGuardrail)
    participant EMB as Nova embeddings (InvokeModel)

    SVC->>SVC: for each cluster in need: 4 most typical photos (384 px JPEG), avoid = empty
    SVC->>SVC: context = one photo per named chip, with its term
    loop attempt 1 at temperature 0, retries at 0.7, at most 1 + 5 calls in total
        SVC->>SVC: pending clusters, largest first, numbered 1..m. Keep map number → cluster ID
        SVC->>CLI: ProposeTerms(Context, Groups with Avoid, Temperature)
        CLI->>LITE: one Converse call, forced tool submit_terms (A retries throttling and 5xx)
        LITE-->>CLI: tool call with groups and terms, token usage
        CLI-->>SVC: Terms by group number (raw, best first), InputTokens, OutputTokens
        SVC->>SVC: map numbers back to cluster IDs, normalise terms, drop duplicates and avoided terms
        SVC->>CLI: Screen(every remaining term of this attempt, in one call)
        CLI->>GR: batches of ≤ 900 chars, a blocked batch is split until each blocked term is isolated
        GR-->>CLI: NONE or GUARDRAIL_INTERVENED with assessments
        CLI-->>SVC: Allowed (input order), Blocked with reasons, Calls
        SVC->>CLI: EmbedTexts(Allowed, concurrency 4)
        CLI->>EMB: one InvokeModel per term, purpose IMAGE_RETRIEVAL
        EMB-->>CLI: 1024-d vector
        CLI-->>SVC: raw vectors in input order
        SVC->>SVC: unit-normalise each vector
        loop each pending cluster, its terms in Nova's order
            alt term blocked by the guardrail
                SVC->>SVC: add to avoid, mark the cluster as hit
            else allowed, and passes the accept bar (own ≥ 0.30, coherence ≥ 0.60)
                SVC->>SVC: FIRST passing term wins. Store term, vector, centroid, size, cycle. Clear unnameable_at_size
            else allowed, but fails the check
                SVC->>SVC: add to avoid, remember it for absorb rules B–D
            end
        end
        SVC->>SVC: retry only clusters with no term AND at least one blocked term
    end
    SVC->>SVC: a cluster still without a term gets unnameable_at_size = size
```

### 9.2 The rules that matter

1. **Group numbers are per request.** Group `i` must have `Number == i+1`, and `suggestaws` rejects anything else with `ErrInvalidRequest`. A retry renumbers the remaining clusters from 1. Never reuse a number→cluster map across attempts.
2. **Largest first.** Sort the groups by chip size, ties by cluster ID. The prompt tells Nova that groups are in that order.
3. **Context is for avoidance only.** Pass one photo per named top-5 chip, with its term, so Nova doesn't propose the same thing again. Nova is not asked to name them. The doc doesn't say which photo to use; the host's most typical photo (the [§5.5](#55-representative-photos) method, top 1) is the natural choice.
4. **Normalise before screening** (B's job; `suggestaws` returns raw strings):
   - lowercase;
   - keep only `a-z 0-9`, space, `&`, `'` and `-`;
   - collapse repeated spaces;
   - accept only 2–3 words;
   - drop duplicates and anything already in that cluster's `avoid`.
5. **One `Screen` call per attempt**, with all clusters' terms together. `Screen` batches internally, so one call is cheapest.
6. **Read `ProposeResult.Terms` carefully:**

   | `res.Terms[n]` | Meaning | B does |
   |---|---|---|
   | non-empty slice | Nova's raw terms, best first | normalise, screen, check |
   | **empty, non-nil slice** | Nova **deliberately refused** the group (prompt rule: "return an empty list for a group that is not safe for work") | no retry for this cluster; it ends the session with no term |
   | **key missing** | Nova gave no answer for that group | not covered by the doc, see [§14](#14-open-questions) |

7. **What gets retried:** only clusters that got no term and had **at least one blocked term**. A refusal is not retried. Safe terms that fail the photo check are not retried either; they feed absorb rules B–D instead.
8. **Avoid lists grow within the session.** Blocked and failed terms go into `Group.Avoid` for the next attempt. The prompt tells Nova not to suggest "these rejected terms or close variants". Whether to persist avoid lists across cycles is an open decision.
9. **Count usage even on failure.** `ProposeTerms` fills `InputTokens` and `OutputTokens` even when it returns `ErrUnexpectedResponse`, because AWS billed the call. Add `ScreenResult.Calls`, and count embedded terms (the embedding call reports no tokens; budget about 4 tokens per term).

### 9.3 Code sketch

This is an illustrative sketch, not a drop-in implementation. `Cluster`, `Chip`, `session` and their helpers stand in for B's own types. The `suggestaws` calls and fields are real.

```go
// attempt runs one labelling attempt for the pending clusters.
func (s *session) attempt(ctx context.Context, pending []*Cluster, temperature float32) error {
	sort.SliceStable(pending, func(i, j int) bool { // largest chip first, ties by ID
		if pending[i].ChipSize != pending[j].ChipSize {
			return pending[i].ChipSize > pending[j].ChipSize
		}
		return pending[i].ID < pending[j].ID
	})

	req := suggestaws.ProposeRequest{Temperature: temperature}
	for i, c := range pending {
		req.Groups = append(req.Groups, suggestaws.Group{
			Number: i + 1, // position in THIS request, never the cluster ID
			Size:   c.ChipSize,
			JPEGs:  s.representativeJPEGs(c, 4), // 384 px long side, cached per photo
			Avoid:  c.Avoid,
		})
	}
	for _, chip := range s.namedTop5 {
		req.Context = append(req.Context, suggestaws.NamedPhoto{Term: chip.Term, JPEG: s.contextJPEG(chip)})
	}

	res, err := s.aws.ProposeTerms(ctx, req)
	s.usage.LiteInputTokens += res.InputTokens // billed even when err != nil
	s.usage.LiteOutputTokens += res.OutputTokens
	s.usage.LiteCalls++
	if err != nil {
		return err // handled per §11.2
	}

	// Map group numbers back to clusters and normalise.
	proposed := map[*Cluster][]string{}
	var toScreen []string
	for i, c := range pending {
		raw, answered := res.Terms[i+1]
		switch {
		case !answered:
			// no answer for this group: see §14
		case len(raw) == 0:
			c.Refused = true // deliberate refusal: never retried
		default:
			terms := normaliseTerms(raw, c.Avoid) // lowercase, charset, 2–3 words, dedupe
			proposed[c] = terms
			toScreen = append(toScreen, terms...)
		}
	}

	screened, err := s.aws.Screen(ctx, toScreen)
	if err != nil {
		return err // ErrGuardrailNotConfigured means: turn suggestions off
	}
	s.usage.GuardrailCalls += screened.Calls

	vectors, err := suggestaws.EmbedTexts(ctx, s.aws, screened.Allowed, suggestaws.DefaultEmbedConcurrency)
	if err != nil {
		return err
	}
	s.usage.EmbeddedTerms += len(screened.Allowed)
	vecByTerm := make(map[string][]float32, len(vectors))
	for i, t := range screened.Allowed {
		vecByTerm[t] = normalise(vectors[i]) // A returns raw vectors
	}

	for _, c := range pending {
		for _, t := range proposed[c] { // Nova's order, best first
			if _, blocked := screened.Blocked[t]; blocked {
				c.Avoid = append(c.Avoid, t)
				c.HitBlocked = true
				continue
			}
			if s.passesAcceptBar(c, vecByTerm[t]) { // own ≥ 0.30, coherence ≥ 0.60
				s.assignLabel(c, t, vecByTerm[t]) // term, vector, centroid, size, cycle
				break
			}
			c.Avoid = append(c.Avoid, t)
			c.FailedTerms = append(c.FailedTerms, t) // input to absorb rules B–D
		}
	}
	return nil
}
```

The session calls `attempt` at temperature 0. It then calls it again at 0.7 with only the clusters where `HitBlocked && no label`, up to `SUGGEST_MAX_RETRIES` (5) more times.

---

## 10. `suggestaws` API reference

### 10.1 Interface and types

```go
type Client interface {
	ProposeTerms(ctx context.Context, req ProposeRequest) (ProposeResult, error)
	Screen(ctx context.Context, terms []string) (ScreenResult, error)
	EmbedText(ctx context.Context, text string) ([]float32, error) // IMAGE_RETRIEVAL, raw vector
}

type ProposeRequest struct {
	Context     []NamedPhoto // already-named chips, one photo each, for avoidance only
	Groups      []Group      // clusters that need a term, largest first; Groups[i].Number == i+1
	Temperature float32      // 0 on the first attempt, 0.7 on retries; must be in [0, 1]
}
type Group struct {
	Number int      // 1-based position in this request, NOT the cluster ID
	Size   int      // photo count shown to the model
	JPEGs  [][]byte // representative photos, already resized and JPEG-encoded (design: 4 × 384 px)
	Avoid  []string // rejected terms for this group
}
type NamedPhoto struct{ Term string; JPEG []byte }

type ProposeResult struct {
	Terms        map[int][]string // group number → raw terms, best first. Empty slice = refused; missing key = no answer
	InputTokens  int
	OutputTokens int
}
type ScreenResult struct {
	Allowed []string          // input order, de-duplicated
	Blocked map[string]string // term → reasons, e.g. "topic:PersonalAttributes,word:women"
	Calls   int               // billed ApplyGuardrail calls
}

// Helper: embed many terms, at most `concurrency` at a time (default 4).
// Vectors come back in input order. The first error cancels the rest.
func EmbedTexts(ctx context.Context, c Client, texts []string, concurrency int) ([][]float32, error)
```

`*AWSClient` implements `Client` and is **safe for concurrent use**, so one instance can serve many albums' cycles at once.

### 10.2 Setup

```go
cfg, err := suggestaws.ConfigFromEnv()                        // env vars in §12.3, defaults filled in
awsCfg, err := suggestaws.NewAWSConfig(ctx, cfg.Region)       // tuned HTTP client, SDK retries OFF
client, err := suggestaws.NewFromAWSConfig(awsCfg, cfg)       // *AWSClient

if client.Config().GuardrailID == "" {
	// Screen would fail with ErrGuardrailNotConfigured. Turn suggestions off at
	// startup rather than paying for a ProposeTerms call first.
}

suggestaws.SetLogger(logger) // optional; otherwise slog.Default()
```

Always build the AWS config with `NewAWSConfig`. It turns the SDK's own retryer off, because `suggestaws` retries by itself. With the SDK retryer also on, every attempt would be multiplied.

### 10.3 `ProposeTerms`: what is sent to Nova 2 Lite

One Bedrock Runtime `Converse` call to `NOVA_LITE_MODEL_ID` (default `us.amazon.nova-2-lite-v1:0`), with `maxTokens` 800, the temperature from the request, and **one forced tool**, `submit_terms`. Because the tool is forced, the reply is always structured JSON, never free text.

The user message is built in this order:

```text
1. PromptIntro
2. If Context is not empty:
     PromptContextHeader
     for each entry:  Already named "<term>":   [image]
3. For each group:
     Group <n> (<size> photos):   (+ " do not suggest these rejected terms or close variants: a, b." if Avoid is set)
     [image] [image] [image] [image]
4. PromptInstructions   (+ "\n" + PromptContextSuffix if Context is not empty)
```

The prompt texts are exported constants (`PromptIntro`, `PromptContextHeader`, `PromptInstructions`, `PromptContextSuffix`). **Include them in B's settings fingerprint** (doc §10): changing a prompt changes what Nova proposes, so stored suggestions must be invalidated.

The instructions ask for 3 terms per group, best first, each from a different angle. In order of preference, a term should name the activity, then the part of the event, then a distinctive setting, then an object only when it is clearly the subject. The rules: 2–3 lowercase words, what sets the group apart from the **other** groups, never people's identity, age, gender, ethnicity, body or clothing, never copied visible text, and safe for work. The full text is in [propose.go](propose.go).

**Tool schema:**

```json
{"type": "object", "required": ["groups"],
 "properties": {"groups": {"type": "array", "items": {"type": "object", "required": ["group", "terms"],
   "properties": {"group": {"type": "integer"}, "terms": {"type": "array", "items": {"type": "string"}}}}}}}
```

**Parsing:**

- The first `toolUse` block is read. No tool block is `ErrUnexpectedResponse`.
- Group numbers outside `1..len(Groups)` are ignored with a warning. On duplicates, the first entry wins.
- Parsing is lenient where models slip: `"2"` is accepted for `2`, a bare string for a one-element list, and `null` for an empty list.
- `usage.inputTokens` and `usage.outputTokens` are returned, **even when parsing fails**.

**Validation before calling AWS** (`ErrInvalidRequest`):

- no groups;
- `Number` not equal to position + 1;
- an empty image;
- a context entry without a term or photo;
- a temperature outside [0, 1].

### 10.4 `Screen`: how terms are checked

```mermaid
sequenceDiagram
    participant SVC as Caller (B)
    participant SCR as Screen
    participant GR as ApplyGuardrail
    SVC->>SCR: Screen(terms)
    SCR->>SCR: drop blank terms and exact duplicates, keep input order
    SCR->>SCR: pack into batches of ≤ 900 chars, joined by newlines
    par every batch in parallel
        SCR->>GR: batch text, source OUTPUT, GUARDRAIL_ID and GUARDRAIL_VERSION
        alt action NONE
            GR-->>SCR: every term in the batch is allowed
        else intervened and the batch holds one term
            GR-->>SCR: that term is blocked, reasons read from the assessments
        else intervened and the batch holds several terms
            SCR->>SCR: split the batch in half and screen both halves in parallel (recursively)
        end
    end
    SCR-->>SVC: Allowed (input order), Blocked (term → reasons), Calls
```

- **Why 900 characters:** each call stays inside one 1,000-character billed text unit.
- **Cost:** typically 1 call per attempt. A batch with one blocked term out of 15 costs about `1 + 2 × log2(15) ≈ 9` calls.
- **Fail closed:** any action other than `NONE` counts as an intervention.
- **Reason format:** comma-separated, de-duplicated:
  - `topic:<name>` (denied topics `PersonalAttributes`, `UnsafeScenes`)
  - `content:<type>` (SEXUAL, VIOLENCE, HATE, INSULTS, MISCONDUCT)
  - `word:<match>` (custom word lists)
  - `profanity:<match>` (managed list)
  - `unknown` if AWS gave no assessment
- **Over-blocking is known.** `boxing match`, `knife skills`, `shooting range` and `blood donation` are blocked by the UnsafeScenes topic. On the 123-term test set, all 40 unsafe or people-describing terms were blocked and none of the 71 real album terms were.
- **Exact matches only.** `Screen` de-duplicates exact strings only. B should normalise first, so `Drum Circle` and `drum circle` don't cost two slots.

The guardrail policy (content filters at HIGH, the PROFANITY list, two custom word lists, two denied topics) is created once by the admin command; see [§15](#15-commands-and-tests). The word lists are in [guardrail.go](guardrail.go).

### 10.5 `EmbedText` / `EmbedTexts`

- **The call:** one `InvokeModel` on `NOVA_MODEL_ID` (default `amazon.nova-2-multimodal-embeddings-v1:0`), with `SINGLE_EMBEDDING`, dimension `NOVA_DIM` (1024) and truncation `END`.
- **The purpose is `IMAGE_RETRIEVAL`.** That's the same purpose as a guest's search query, so a term is checked the way a real search would run. The photos were indexed with `GENERIC_INDEX`.
- **The vector is returned raw.** B must unit-normalise it before dot products with `X` and before storing it.
- **Errors:** a vector of the wrong length is `ErrUnexpectedResponse`, and a blank text is `ErrInvalidRequest`.
- **`EmbedTexts`** runs up to 4 at once, keeps input order, and cancels the rest on the first error. Its error wraps the original, as `embed "<term>": …`.

---

## 11. Errors, retries and timeouts

### 11.1 Who retries what

```mermaid
flowchart LR
    subgraph B["System B"]
        CY["Cycle (300 s deadline via ctx)"] --> BR["Business retry: re-ask Nova for clusters<br/>whose terms were blocked (up to 5 more calls)"]
        CY --> SC["Scheduler: a failed cycle is<br/>retried at the next trigger"]
    end
    subgraph A["suggestaws"]
        TR["Transport retry per AWS call:<br/>throttling, 5xx, ModelNotReady, timeouts,<br/>connection errors. 6 attempts,<br/>backoff 1 s, 2 s, 4 s, 8 s, 16 s (cap 30 s),<br/>jittered to 50–100%"]
    end
    BR --> TR
```

The two layers never overlap. `suggestaws` only retries failures that are the network's or AWS's fault. B only retries decisions: a term was blocked, so B asks again. A call that keeps failing spends at most about 31 s backing off before `suggestaws` gives up with `ErrRetryable`, and the 300 s cycle deadline bounds everything. **The caller's context ending is never retried.**

### 11.2 Error table: what B should do

Every error wraps the original AWS error, so `errors.As(err, &smithy.APIError)` and similar still work. Use `errors.Is` with the sentinels:

| Error | Cause | Retried inside A? | B should |
|---|---|---|---|
| `ErrRetryable` | Throttling, `ServiceUnavailable`, `InternalServer`, `ModelNotReady`, `ModelTimeout`, `TooManyRequests`, any 5xx, connection error, read timeout, **still failing after 6 attempts** | yes, 6 attempts | Fail the cycle: roll back and keep serving the previous chips. The scheduler retries at the next trigger. Log it |
| `ErrAuth` | `AccessDenied`, `UnrecognizedClient`, `InvalidSignature`, `ExpiredToken`, `MissingAuthenticationToken` | no | Fail the cycle **and alert**: retrying won't help until credentials or IAM are fixed |
| `ErrGuardrailNotConfigured` | `GUARDRAIL_ID` is empty | no | Turn suggestions off (**fail closed**) and let the UI show why. Better: check `client.Config().GuardrailID` at startup |
| `ErrUnexpectedResponse` | AWS answered in the wrong shape: no `submit_terms` call, undecodable tool input, wrong vector length | no | Add the returned token counts to usage (the call was billed), then treat it as a failed attempt: re-ask at 0.7 within the same retry budget |
| `ErrInvalidRequest` | Bad input: no groups, wrong numbering, an empty image, temperature out of range, blank text | no | A bug in B. Fail the cycle and fix the caller |
| `context.DeadlineExceeded` / `context.Canceled` | The cycle's 300 s deadline, or shutdown | no | Fail the cycle; nothing is written |
| any other error | e.g. a `ValidationException` from AWS | no | Fail the cycle and log it |

### 11.3 Timeouts

| Setting | Value | Where |
|---|---|---|
| Connect / TLS handshake | 10 s | `NewHTTPClient` |
| Response (read) timeout | 60 s. Converse isn't streamed, so this is the time Nova may think | `NewHTTPClient` |
| Connection pool | 32 | `NewHTTPClient` |
| Whole cycle | **300 s**, set by B with `context.WithTimeout` | B |

A cycle that calls AWS takes 3–8 s, almost all of it waiting on Nova 2 Lite. A cycle with nothing to label takes about 0.02 s.

### 11.4 Logging

`suggestaws` logs through `log/slog`: `slog.Default()`, or the logger set with `SetLogger`. One line per operation carries `op`, `model_id` or `guardrail_id`, `duration_ms` and the counts (groups, images, tokens, terms, calls, blocked). Retries log a warning with `attempt`, `max_attempts` and `retry_in_ms`. It never logs image bytes or credentials.

---

## 12. Data model, constants and cost

### 12.1 Tables (System B)

*Doc §4.* These assume Postgres with pgvector; any store with float arrays works. **Tracking only works if last cycle's members, centroids, labels and absorptions survive to the next cycle.**

| Table | Key | Columns | Why it is needed |
|---|---|---|---|
| `suggest_album_state` | album_id | photo_count_at_last_cycle, next_threshold, threshold_hit_at, last_upload_at, last_cycle_no, cluster_seq, running, updated_at | Scheduler and ID generation |
| `suggest_cluster` | album_id, cluster_id | status (alive / retired), parent_id, born_cycle, size, centroid vector(1024), unnameable_at_size, absorbed_into, absorbed_centroid vector(1024), absorbed_size, updated_cycle | Identity, drift, lineage, unnameable and absorption memory |
| `suggest_cluster_member` | album_id, photo_id | cluster_id, cycle_no | Last cycle's membership: the input to matching |
| `suggest_label` | album_id, cluster_id | term, term_vector vector(1024), labelled_centroid vector(1024), labelled_size, labelled_cycle | The term. Its vector makes the label check free; its centroid gives drift |
| `suggest_chip` | album_id, rank | host_cluster_id, term, photos, member_cluster_ids int[] | What the UI shows; rebuilt every cycle |
| `suggest_cycle` | album_id, cycle_no | trigger, photo_count, started_at, finished_at, status, error, events jsonb, checks jsonb, usage jsonb, cost_usd | Audit, debugging and cost reporting |

**Rules:**

- **Cluster IDs** are per album, generated from `cluster_seq` (C01, C02 …), and **never reused**.
- **Labels stay on hidden clusters.** A cluster that drops out of the top 5 keeps its row and its label, so it can come back without an AWS call.
- **Retired clusters** keep their label and centroid, so they can be revived.
- **One transaction per cycle.** If anything fails, nothing is written.
- **One cycle at a time per album**, using the running flag, a row lock or an advisory lock, released in a `finally`.
- **Deletions:** a deleted photo is simply absent from the next snapshot. Matching only counts photos present in both cycles.

### 12.2 System B constants

*Doc §10.* Make these configurable, but change one at a time and replay an album before shipping. **Any change must invalidate stored suggestions:** fingerprint these together with the prompt texts and model IDs.

| Constant | Default | Section | What it controls |
|---|---|---|---|
| `SUGGEST_MAX_TERMS` | 5 | §8 | Chips per album |
| `SUGGEST_MAX_RETRIES` | 5 | §9 | Extra Nova calls for clusters whose terms were all blocked (1 + 5 calls in total) |
| `SUGGEST_MIN_CLUSTER_SIZE` | 5 | §5.2 | Smallest nameable cluster |
| `MIN_CLUSTER_SHARE` | 0.02 | §5.2 | Minimum size as a share of the album, if larger |
| `MAX_CLUSTERS` | 12 | §5.2 | Upper bound on k |
| `MIN_SEEDED_SIZE` | 2 | §5.4 | Seeds attracting fewer photos are dropped |
| `REPS_PER_GROUP` | 4 | §5.5 | Photos per cluster sent to Nova |
| `PHOTO_SIDE` | 384 px | §5.5 | Long side of photos sent to Nova (about 250 tokens each) |
| `CONT_RETENTION` / `CONT_ORIGIN` | 0.5 / 0.5 | §6.2 | Continue |
| `SPLIT_RETENTION` | 0.25 | §6.2 | Weak continue and split |
| `MERGE_ORIGIN` | 0.3 | §6.2 | Merge, and the minimum origin for weak continue or split |
| `BIRTH_NEW_SHARE` | 0.7 | §6.2 | Birth when this share of photos is new |
| `REVIVE_COS` | 0.9 | §6.2 | Revive a retired labelled cluster |
| `DRIFT_FLAG` | 0.15 | §6.3, §8.1 | Drift flag; reopens a saved absorption |
| `CHECK_TOP_K` | 20 | §7.1 | Results examined by the label check |
| `HOME_SHARE` | 0.20 | §7.1 | A cluster with this share of the results is "home" |
| `OWN_MIN` / `COHERENCE_MIN` | 0.30 / 0.60 | §7.2 | Accept a new term |
| `KEEP_OWN` / `KEEP_COH` | 0.20 / 0.50 | §7.2 | Keep a stored term |
| `MERGE_JACCARD` | 0.40 | §7.5 | A new term duplicates an existing chip |
| `ABSORB_SHARE` / `ABSORB_COS` | 0.30 / 0.90 | §8.2 A | Pre-call absorb |
| `JOINT_OWN` / `JOINT_COH` | 0.20 / 0.80 | §8.2 B | Joint label |
| `POST_ABSORB_SHARE` | 0.50 | §8.2 D | Vote absorb |
| `UNNAMEABLE_REGROW` | 1.5 | §8.1, §8.3 | Growth that reopens an unnameable cluster or a saved absorption |
| `MAX_FILL_ROUNDS` | 3 | §8.1 | Labelling rounds per cycle |
| `RETRY_TEMPERATURE` | 0.7 | §9 | Nova temperature on retries (0 on the first attempt) |
| `GENERATION_TIMEOUT` | 300 s | §11.3 | Deadline for one cycle |
| Thresholds | 100, 300, 700, 1,500, +1,600 | §4 | Cycle thresholds |
| Quiet / timer / final | 10 / 30 / 120 min | §4 | Cycle triggers |

### 12.3 `suggestaws` configuration

| Env | Default | Notes |
|---|---|---|
| `AWS_REGION` | `us-east-1` | Both Nova models and Guardrails are offered there |
| `NOVA_LITE_MODEL_ID` | `us.amazon.nova-2-lite-v1:0` | Cross-region inference profile |
| `NOVA_MODEL_ID` | `amazon.nova-2-multimodal-embeddings-v1:0` | Must be the model the photo vectors were made with |
| `NOVA_DIM` | `1024` | 256, 384, 1024 or 3072; **must match the stored photo vectors** |
| `GUARDRAIL_ID` | none | Without it, `Screen` fails closed |
| `GUARDRAIL_VERSION` | `DRAFT` | **Pin a numbered version in production** (`suggestguardrail -publish`) |

**IAM:**

- `bedrock:InvokeModel` on both models and the inference profile.
- `bedrock:ApplyGuardrail`.
- The admin command also needs `bedrock:ListGuardrails`, `CreateGuardrail` and `UpdateGuardrail`, plus `CreateGuardrailVersion` with `-publish`.

### 12.4 Cost per cycle

*Doc §11.* Prices are from third-party trackers and not yet confirmed on AWS's pricing page.

```text
cycle cost ≈ (photos_sent × 250 + 900) × $0.33 / 1M        Nova 2 Lite input (about 74% of the cost)
           + output_tokens × $2.75 / 1M                     Nova 2 Lite output (70–300 tokens a call)
           + guardrail_calls × $0.0003                      ApplyGuardrail
           + embedded_terms × 4 × $0.135 / 1M               text embedding
```

Nova 2 Lite input grows with the number of photos sent, which is why the design saves money by sending fewer clusters. Estimates:

| Album | Full regeneration | Tracking |
|---|---|---|
| 909 photos, 4 cycles (measured) | $0.0191 | $0.0065 |
| 2,000 photos, 5 cycles | about $0.025 | about $0.008–0.010 |
| Each blocked-term retry | n/a | about $0.0005–0.002, + $0.0003 per guardrail call |

---

## 13. Edge cases

| Case | Behaviour |
|---|---|
| Album smaller than 5 photos | No clusters, no chips, no AWS call |
| Album of 5–9 photos | One cluster, at most one chip |
| Every term blocked or refused | Fewer chips. **Never pad with weak terms** |
| Guardrail not configured | Suggestions off (fail closed), and the UI shows why |
| Photo deleted | It disappears from the next snapshot. A shrinking cluster may fall below `min_size` and lose its chip |
| Photo re-indexed (new embedding) | Treat it as removed and added |
| Cycle fails or times out | Keep serving the previous chips; the scheduler retries at the next trigger |
| Uploads during a cycle | Not in this cycle's snapshot; they count towards the next one |
| A second cycle for the same album | Skipped while the first holds the lock |

---

## 14. Open questions

From the design doc (§12.4):

- Narrow the guardrail's UnsafeScenes topic for sports, cooking and medical scenes?
- Retry clusters whose safe terms all fail the photo check? (Today: no.)
- Persist avoid lists across cycles, so a regrown unnameable cluster isn't offered the same failed terms again?

Gaps found while writing this README. The doc doesn't decide them; B should:

- **A group missing from `ProposeResult.Terms`** (Nova skipped it, rather than refusing with an empty list). This is not a deliberate refusal, so the natural choice is to re-ask it in the next attempt like a blocked cluster. The doc's retry rule only mentions blocked terms.
- **`ErrUnexpectedResponse` from `ProposeTerms`.** This README suggests treating it as a failed attempt within the same retry budget. If the session ends without any successful attempt, B must decide whether to mark the clusters unnameable or fail the cycle. Failing the cycle avoids blocking a cluster for 1.5× growth because of a model glitch.
- **Repeated failures.** A cycle that keeps failing (for example `ErrAuth`) leaves `threshold_hit_at` set, so the sweeper would re-enqueue it on every sweep. Consider a backoff, such as storing the last failure time in `suggest_album_state`.

---

## 15. Commands and tests

```sh
# Create or update the guardrail (policy in guardrail.go) and print GUARDRAIL_ID / GUARDRAIL_VERSION.
# Re-running updates the guardrail with the same -name. -publish also creates a numbered version.
go run ./cmd/suggestguardrail -env facev2/.env [-region us-east-1] [-name smart-search-suggestions] [-publish]

# One real call of each operation (well under $0.001).
# The first 4 photos (by name) in -input form group 1. -probe is a term the guardrail should block.
go run ./cmd/suggestawssmoketest -env facev2/.env -input ./cmd/input_image -guardrail-id <id> [-probe "drunk guests"]
```

`go test ./suggestaws/` runs against a mocked SDK, with no AWS calls. It covers the System A rows of doc §12.1:

- the forced tool and the content order, avoid lists in group headers, and the context block;
- usage parsing, and a refusal returned as an empty slice;
- guardrail batching (≤ 900 chars) and splitting, with reasons;
- throttling → `ErrRetryable` after 6 attempts, and `AccessDenied` → `ErrAuth` at once.

The System B tests that the doc lists (doc §12.1) should run against a **fake `suggestaws.Client`**, with no AWS:

- `choose_k` and minimum size;
- seeded runs keeping IDs;
- matching events;
- hysteresis and chip-level own;
- absorb rules A–D;
- absorption persistence;
- re-entry with 0 calls;
- exactly 1 + 5 calls when every term of a group is blocked;
- the four scheduler examples;
- no half-written state after a mid-cycle failure.

Finish with one real-album replay against the real `suggestaws` (about $0.01).
