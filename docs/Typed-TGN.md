# Typed temporal graph pilot

This pilot asks whether a standard Temporal Graph Network with typed inputs surfaces cases the fixed rule misses beyond the saved three-history logistic model. It uses the same chronological fitting, tuning, and validation file targets and the same retrospective 10-per-day review budget as the [file-context study](File-Context.md). The model uses the original TGN identity-embedding variant, which reads the two endpoint memories directly. [Original TGN paper](../Reading%20Library/Rossi-et-al-TGN.pdf)

## Graph and arrival contract

Build one temporal multigraph with separate user and computer node namespaces. Each source row becomes a directed user-to-computer edge at its recorded timestamp. The edge carries a one-hot action from file open, file write, logon, logoff, device connect, or device disconnect. Multiple observations on an endpoint pair remain separate edges. Deliver information to both endpoint memories. Use the same seven focal file features as the logistic reference and fit their standardization on the fitting period alone. The active logistic model computes its own saved type-specific counts and gaps from the same source stream.

For a timestamp group, read each participant's memory from strictly earlier groups, score all focal file events, then commit the group's messages. Concatenate both earlier endpoint memories, the edge's action vector, and a learned cosine encoding of hours since the receiving node's last event. Average simultaneous incoming messages per node and update its 16-dimensional memory with a shared GRU. Initialize unseen nodes with zeros. Node IDs address memories. The arrival classifier is a 24-unit ReLU layer and a logit readout on the two endpoint memories and seven focal features.

The implementation can process disjoint timestamp groups in parallel. Assign each group a level one greater than the largest previous level on any touched node within its block. Two groups at the same level have disjoint endpoints. Every earlier update on a touched node is processed before its next score. Because this model reads only the two focal endpoint memories, the reordered execution gives the same state reads as a chronological timestamp-group replay. A fixture checks the two executions against each other, checks that changing a tied action leaves earlier and tied scores unchanged, and checks that gradients reach memory and time encoding.

## Fitting and evaluation

Use one exploratory fit with seed 42. Train the classifier and memory together by binary cross-entropy on file-event answer-key matches, treating unmatched targets as benchmark background. Each epoch replays warmup and walks the fitting stream in blocks of about 4,096 edges, extending each block through its final timestamp group. Use truncated backpropagation through each block, Adam at learning rate 0.003, and gradient norm capped at 1. Detach the carried memory at block boundaries. Run four epochs and choose the first checkpoint with maximum average precision on the earlier tuning period. Rebuild tuning memory from the full earlier prefix under each epoch's fixed weights. Then replay validation using the selected checkpoint and its prefix memory.

Use the same file IDs, timestamp boundaries, marks, and annotations as the saved comparison. Rank all validation file events by score within each source day, breaking score ties by raw file ID. Report overall average precision, annotated event hits, distinct cases, and both event and case hits among events where the rule never triggers. Save the exact gains and losses relative to the frozen logistic comparator. The original test period is outside this pilot.

```sh
python3 -m pip install -r requirements-tgn.txt
python3 -B tools/file_context_tgn.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --output runs/file-context-tgn
```

## Results

The pre-test graph contains 4,004 nodes and 3,023,293 events. Warmup, fitting, tuning, and validation contribute 52,043, 1,969,993, 490,188, and 511,069 events respectively. Optimization uses only the 488,604 file targets in the fitting period. Checkpoint selection uses 123,466 later file targets. The scored validation period contains 130,787 file targets, 842 annotated events, and 33 cases, with 770 review slots across 77 days.

| Model | Average precision | Event hits / 842 | Cases / 33 | Rule-negative average precision | Rule-negative hits / 91 | Rule-negative cases / 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed TGN-id | 0.8571 | 409 | 28 | 0.0381 | 10 | 5 |
| Saved three-history logistic | 0.9783 | 447 | 28 | 0.8128 | 15 | 5 |
| Fixed rule | 0.8529 | 423 | 23 | 0.0007 | 0 | 0 |

TGN and logistic surfaced exactly the same 28 cases overall and the same five cases through rule-negative hits. TGN acquired 77 annotated events and displaced 115 compared with the logistic queue. It retained 10 of the logistic queue's 15 rule-negative event hits. All of those hits came from family 1. Neither learned model surfaced the two rule-negative annotations from family 3 or the 36 from family 4.

The selected checkpoint was epoch four. Tuning average precision rose at each checkpoint from 0.0608 to 0.6914, so the outcome describes one four-epoch TGN-id fit. Training and evaluation after the dependency was available took about 68 seconds on the local CPU, including feature and graph construction. Validation replay under the selected weights took 0.80 seconds with the graph schedule and prefix memory ready.

The two saved reference scores reproduced exactly. A separate daily sort reproduced each queue size and its annotated hits. Reloading the selected weights and replaying validation from zero memory via its full prefix with smaller blocks preserved the review rows. The local evidence in `runs/file-context-tgn` includes the selected weights, score vectors, paired case and event changes, and the checkpoint replay check. Independent research review is pending.

## Ten-epoch continuation

The four-epoch run saved its selected weights. To continue the same optimization, replay seed 42 from initialization, verify the fitting loss and tuning average precision at each of the first four epochs, and verify exact equality with the saved epoch-four weights. Continue with the same Adam optimizer through epoch 10. Use the same graph, file targets, chronological partitions, and review budget. Select the checkpoint by tuning average precision as in the original protocol.

```sh
python3 -B tools/file_context_tgn.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --output runs/file-context-tgn-10 \
  --epochs 10 \
  --verify-prefix runs/file-context-tgn
```

Tuning average precision rose from 0.6914 at epoch four to 0.8860, 0.9119, 0.9392, 0.9644, 0.9827, and 0.9916 at epochs five through ten. Epoch 10 was selected. The same 130,787 validation file events included 842 annotated events across 33 cases and 770 review slots across 77 days. The rule-negative subset contained 91 annotated events across 11 cases.

| Model | Validation average precision | Event hits / 842 | Cases / 33 | Rule-negative average precision | Rule-negative hits / 91 | Rule-negative cases / 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed TGN-id, epoch 4 | 0.8571 | 409 | 28 | 0.0381 | 10 | 5 |
| Typed TGN-id, epoch 10 | 0.9763 | 450 | 28 | 0.4664 | 16 | 5 |
| Saved three-history logistic | 0.9783 | 447 | 28 | 0.8128 | 15 | 5 |

The ten-epoch queue brought in 82 annotated events and displaced 79 compared with logistic regression. Among rule-negative hits, it brought in three and displaced two. All three learned queues surfaced the same 28 cases and the same five rule-negative cases. The additional training raised event yield in this single-seed exploratory run. The result gives no additional case coverage.

The exact four-epoch prefix replay matched. Reloading the checkpoint with the original blocks reproduced every validation score exactly. Halving the block size preserved review membership and order, with a maximum absolute logit difference of 0.000084. The `runs/file-context-tgn-10` bundle includes scores, weights, paired changes, prefix checksums, and the epoch-ten optimizer state. The original four-epoch runner is archived with its evidence in `runs/file-context-tgn/file_context_tgn.py`.

## Interpretation and stopping point

The project owner closed this pilot at epoch 10 on 30 November 2026. The saved three-history logistic model remains the active baseline. The epoch-ten TGN checkpoint is the reference for this learned-memory pilot.

Training length materially affected the comparison. The epoch-ten TGN recovered 41 more annotated events than its exact epoch-four prefix. Its overall validation average precision approached the logistic result. The four-epoch comparison therefore measures an earlier point on this optimization trajectory.

The review queues differed much more in event membership than in event count. Compared with logistic regression, the TGN traded 79 annotated hits for 82 others and surfaced the same cases. On the rule-negative subset, logistic ranked the full subset better by average precision, and the TGN surfaced one more event in the shared daily budget. Subset average precision and hits in the full queue measure different ranking questions.

The result shows that learned endpoint memory can reach comparable event yield on this validation stream. It provides zero additional case coverage here. The estimate comes from one seed and a period where family 4 accounts for 787 of 842 annotations. The TGN-id variant reads endpoint memories directly, so explicit neighborhood aggregation remains a separate question.

## Raw and relative history counts

This preprocessing experiment compares the verified plain TGN with two versions that receive explicit activity summaries. All three use the [same graph and file populations](#ten-epoch-continuation). The saved three-history logistic model is a reference. The fixed rule defines a secondary diagnostic subset.

### Count construction

For a focal file row at time `t`, select a scope `s` and an observed action `a`. The scopes are the user, computer, and exact user–computer pair. The six actions are file open, file write, logon, logoff, device connect, and device disconnect. Count earlier rows separately even when they repeat an action or share an earlier timestamp. The lookbacks are one hour, 24 hours, and seven days. For lookback `w`, the recent count `C` includes rows in `[t - w, t)`. For example, two earlier logons by the focal user on the focal computer contribute two to the pair logon count. Every observation at `t` is excluded.

For the relative count, take up to four adjacent, nonoverlapping reference windows ending at or before `t - w`. The first is `[t - 2w, t - w)`. Estimate the expectation `mu` as the total event count in the available reference windows divided by their number. The raw input is `log(1 + C)`. The relative input is `log(1 + C) - log(1 + mu)`. If the recent count is two and earlier windows average one, the relative input is `log(3/2)`. Both summaries use a zero placeholder when there is no reference window.

Use the first observed source timestamp as the start of its recorded span. A reference window is available when its full interval lies within that span through the focal cutoff. Both models receive the fraction of the recent window inside the recorded span and the number of available reference windows, scaled by four. This documents calendar coverage from the release. The release supplies no independent sensor-uptime table. Both models also receive the same cumulative log counts for each scope and action from the source start to the strict cutoff. The 90 added fields comprise 54 rolling summaries, 18 cumulative counts, and 18 coverage fields.

To compute prefix counts efficiently, sort encoded scope and timestamp keys and use left-bound binary searches. The difference between searches at two cutoffs counts the half-open interval between them. For the relative reference, all eligible earlier windows are adjacent, so one count over their union equals the sum of their individual counts. A direct fixture verifies the indexed computation for strict timestamp ties, left boundaries, missing support, and multiple scopes.

### Fitting and comparison

At scoring time, project the count features into the existing decoder's first hidden layer. Initialize that projection to zero and preserve the existing decoder and memory initialization. The two count models have the same number of parameters. The TGN messages and memory update architecture follow the plain model. Fit the count scalers on the fitting rows and train both models end to end for 10 epochs with seed 42 and the original optimizer. Select each checkpoint by the highest tuning average precision, using the earliest epoch to break ties. Replay the saved plain model and saved logistic reference on the same validation rows and verify their score arrays exactly.

Report average precision, annotated event hits, and distinct cases at the same 10 reviews per day. Record exact gained and lost events and cases against plain TGN and logistic and between the count arms. Report events the fixed rule never flags as a separate diagnostic. All outcomes are exploratory on the existing r5.2 validation period.

```sh
python3 -B tools/file_context_tgn_counts.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --plain-run runs/file-context-tgn-10 \
  --output runs/file-context-tgn-counts
```

### Results

Fitting used 488,604 file events with 347 annotations. Checkpoint tuning used 123,466 with 305 annotations. The validation comparison used 130,787 file events, 842 annotations across 33 cases, and 770 review slots over 77 days. All validation targets had four reference windows for each source and lookback. The rule-negative subset included 91 annotated events across 11 cases.

| Model | Validation average precision | Event hits / 842 | Cases / 33 | Rule-negative hits / 91 | Rule-negative cases / 11 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain TGN, epoch 10 | 0.9763 | 450 | 28 | 16 | 5 |
| TGN with raw counts, epoch 8 | 0.9714 | 446 | 30 | 20 | 7 |
| TGN with relative counts, epoch 10 | 0.9693 | 448 | 31 | 27 | 8 |
| Saved logistic | 0.9783 | 447 | 28 | 15 | 5 |
| Fixed rule | 0.8529 | 423 | 23 | 0 | 0 |

Plain TGN and logistic surfaced the same 28 cases. Raw counts preserved those cases and added one case each from families 1 and 3. Relative counts preserved those 30 cases and added a further family 1 case. Every added case was surfaced through an event the fixed rule never flagged. Relative counts gained 18 annotated events and displaced 16 relative to raw counts, including eight gains and one displacement in the rule-negative subset. Compared with plain TGN, both count models added 125 annotated events to their queues. Raw counts displaced 129, and relative counts displaced 127.

Rule-negative average precision rose from 0.4664 for plain TGN to 0.5453 for raw counts and 0.5694 for relative counts. The saved logistic model reached 0.8128 over that subset and surfaced fewer of its annotated events in the full daily queue. The count models provided broader case coverage on this validation period at similar event yield. This is one paired seed. It supports a development candidate for independent confirmation.

### Runtime and verification

| Model | Fit and checkpoint tuning | Median validation scoring with inputs ready |
| --- | ---: | ---: |
| Plain TGN | 129.4 s | 0.823 s |
| TGN with raw counts | 141.8 s | 0.902 s |
| TGN with relative counts | 140.9 s | 0.900 s |
| Saved logistic | Prior fit | 0.0208 s |

Fit times sum all ten epochs and include the tuning and prefix replays. The plain TGN fit time comes from its earlier run. The local CPU scoring measurements are medians of three replays of all 130,787 validation rows, at one thread per scorer. The TGN timings include validation memory updates. Data loading, feature computation, and evaluation are separate. A separate replay measured 12.5 seconds to build both sets of count features with their shared fields. The complete comparison run took 317.0 seconds, including preparation and both new fits.

Direct enumeration from raw events matched 1,566 tested action–scope–window combinations on 29 file events. Reloading the saved models and count scalers reproduced the three TGN score vectors exactly. An independent daily sort reproduced the queue sizes and annotated hits. Local scores, exact case and event exchanges, fitted weights, count checks, and runtime measurements are in `runs/file-context-tgn-counts`. Independent research review is pending.

### Queue audit

This descriptive audit reconstructed the three saved TGN queues from their validation scores and the original answer-key join. A daily rank of 1 is the highest score on that source day, with raw IDs breaking ties as in the original evaluation. No model fitting was needed.

| Cohort | Plain TGN hits | Raw-count TGN hits | Relative-count TGN hits |
| --- | ---: | ---: | ---: |
| Family 1, 53 annotated events | 16 | 19 | 26 |
| Family 3, 2 annotated events | 0 | 1 | 1 |
| Family 4, 787 annotated events | 434 | 426 | 421 |
| All annotated events | 450 | 446 | 448 |

Relative to plain TGN, raw counts gained 125 annotated events and lost 129. Relative counts gained 125 and lost 127. Of those losses, 128 and 126 respectively were from family 4. All three models surfaced all 23 family 4 cases, and both count models retained all 28 plain TGN cases. The largest per-case hit losses were concentrated in retained family 4 cases. The same three cases moved from 26, 37, and 23 hits with plain TGN to 14, 26, and 15 with raw counts and to 13, 26, and 15 with relative counts.

Both count versions added one family 1 case and one family 3 case. Relative counts added another family 1 case. For the three added cases, the best daily ranks went from 13, 21, and 23 with plain TGN to 4, 10, and 13 with raw counts and to 4, 10, and 6 with relative counts. On the five days when relative counts surfaced an added case, plain TGN used all ten slots for annotated family 4 events. All three models retained ten annotated hits on each of those days. The relative model's period-wide loss of two event hits came from other days.

Raw counts added five rule-negative events and lost one. Relative counts added twelve and lost one. Every gained event in both comparisons was flagged as a file open from removable media, a flag that makes the fixed rule inapplicable. Of the twelve rule-negative gains with relative counts, ten had a prior connect on the same user–computer pair in the previous hour. The same rule-negative event fell from rank 10 with plain TGN to 11 with both count versions, and its case remained represented. Relative counts gained seven rule-negative hits and one case over raw counts, including eight gained events and one lost event.

The audit identifies which events competed for the daily review budget and describes their observed context. It measures associations from one fitted seed. The count models were trained end to end, so attributing a rank change to an individual count would require a separate controlled test.

```sh
python3 -B tools/audit_tgn_count_queues.py \
  --data Data/CERT \
  --run runs/file-context-tgn-counts \
  --output runs/file-context-tgn-counts/queue-audit.json
```

The local audit records case and event IDs, daily ranks, feature values at arrival, and gains and losses by case and day.

### Review budget sensitivity

Replay the three saved score vectors in parallel at 20 reviews per day. The original validation events, scores, checkpoints, annotations, and daily tie-break define the replay. This calculation reproduced the 10-per-day queues before expanding them. It needed no new fitting.

| Model | Annotated hits / 842 | Cases / 33 | Rule-negative hits / 91 | Rule-negative cases / 11 |
| --- | ---: | ---: | ---: | ---: |
| Plain TGN | 689 | 31 | 40 | 8 |
| TGN with raw counts | 690 | 33 | 44 | 10 |
| TGN with relative counts | 690 | 33 | 49 | 10 |

Each model used 1,540 review slots across 77 days. Both count models kept every plain TGN case and added the same two cases, one from family 1 and one from family 3. Relative counts exchanged 16 annotated events in each direction compared with raw counts and surfaced five more rule-negative hits. One case in family 4 was present through a rule-positive hit and remained absent from the rule-negative queue for all three models.

For each case, its best daily rank is the smallest rank of any of its annotated events across the validation period. A case appears at cap B exactly when this rank is at most B. Both count models first reach all 33 annotated cases at 15 reviews per day. Plain TGN first reaches 33 at 23 per day. These thresholds are descriptive of the saved rankings on this validation period. Relative counts moved three cases to lower best daily ranks than raw counts, from 13 to 6, 12 to 11, and 6 to 4. The other 30 best ranks were equal. The additional 770 reviews between the two budgets yielded 239, 244, and 242 added annotated events for plain, raw, and relative TGN.

The difference between the count models is clearest at the tighter review budget and in where they allocate event hits. Full case coverage at 20 leaves headroom in first-hit ranks, review efficiency, and the rule-negative subset. A structural feature could improve these outcomes if it provides information beyond activity and pair familiarity. A matched comparison of each count representation with and without that feature would test whether topology and relative counts are complementary. These are hypotheses for a separate study.

```sh
python3 -B tools/evaluate_tgn_count_budget.py \
  --data Data/CERT \
  --run runs/file-context-tgn-counts \
  --budget 20 \
  --output runs/file-context-tgn-counts/budget-20.json
```

The local replay record contains the exact case and event sets, best ranks, coverage by budget, and input checksums.

## Grouping follow-up

The [scoring-only grouping study](TGN-Grouping.md) compares five ways to turn past topology into scoring features for the saved relative-count design.
