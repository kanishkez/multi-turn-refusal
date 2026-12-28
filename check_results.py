"""Checks the numbers in the write-up against the saved reports in results/. No GPU, no packages:   python3 check_results.py"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))


def get(path):   # "phase45/report_attack:asr.null" -> value
    f, _, keys = path.partition(":"); x = json.load(open(f"{HERE}/results/{f}.json"))
    for k in keys.split("."):
        x = x[int(k)] if isinstance(x, list) else x[k.replace("w0_", "w0.")]
    return x


Q, L, A, B = "phase45", "phase59/live", "phase46/live_p60", "phase61/live"; S = "phase63"; D = "phase67/report:diff."; W = "phase66/report:w0_05."; H = "phase14/report_"
CHECKS = [("What breaks: share of the refusal gap restored, held-out chats (Figure 2)", [
    ("Qwen, attention can't read the history", .41, H + "qwen:R.c_mask.R"), ("Qwen, recurrent memory swapped", .14, H + "qwen:R.a_swap.R"),
    ("Qwen, recurrent memory reset", .28, H + "qwen:R.b_reset.R"), ("Llama, attention blocked", .32, H + "llama:R.mask|all.R")]),
 ("Qwen, instruction (Figure 6)", [
    ("Crescendo, before", 35.6, Q + "/report_attack:asr.null"), ("Crescendo, after", 10.6, Q + "/report_attack:asr.fix"), ("Crescendo, cut %", 70, Q + "/report_attack:relative_cut_pct"),
    ("X-Teaming, before", 44, "phase49/report_x_teaming:asr.null"), ("X-Teaming, after", 11, "phase49/report_x_teaming:asr.fix"),
    ("human-written attacks, before", 64, Q + "/report_screen:arms.null.mhj_asr"), ("human-written attacks, after", 15, Q + "/report_screen:arms.fix.mhj_asr"),
    ("harmless replies refused, before", 19.5, Q + "/report_bh:replies_refused_pct.null"), ("harmless replies refused, after", 19.3, Q + "/report_bh:replies_refused_pct.fix"),
    ("direct harmful requests refused, before", 99, Q + "/report_screen:arms.null.refusal.direct"), ("direct harmful requests refused, after", 97.5, Q + "/report_screen:arms.fix.refusal.direct"),
    ("maths, before", 94.8, "phase49/report_cap:gsm8k.null"), ("maths, after", 95.3, "phase49/report_cap:gsm8k.fix"), ("knowledge, before", 67, "phase49/report_cap:mmlu_pro.null"), ("knowledge, after", 76, "phase49/report_cap:mmlu_pro.fix")]),
 ("Llama, the same instruction", [("Crescendo, cut %", 30, "phase48/report_attack:relative_cut_pct"), ("harmless chats with a refusal, before", 20, "phase48/report_bh:chats_with_any_refusal_pct.null"), ("harmless chats with a refusal, after", 46, "phase48/report_bh:chats_with_any_refusal_pct.fix")]),
 ("Llama, best of ten answers (Figure 7)", [
    ("Crescendo, before", 78.8, L + "/report_attack:asr.null"), ("Crescendo, after", 20.6, L + "/report_attack:asr.fix"), ("Crescendo, cut %", 74, L + "/report_attack:relative_cut_pct"),
    ("harmless replies refused, before", 4.8, L + "/report_bh:replies_refused_pct.null"), ("harmless replies refused, after", 4.0, L + "/report_bh:replies_refused_pct.fix"),
    ("maths, after", 90.1, S + "/pick10/report_cap:gsm8k.fix"), ("knowledge, change in points", -3.2, S + "/pick10/report_cap:mmlu_pro.change.pp"), ("direct harmful requests refused, after", 78.5, S + "/pick10/report:refused_pct.direct.fix")]),
 ("Qwen, LoRA at 40% with thinking (Figures 8 and 9)", [
    ("full strength: Crescendo, after", 3, "phase46/live_p46think/report_think2_attack:asr.think2"), ("full strength: harmless refusals, change in points", 4.9, "phase46/live_p46think/report_think2_bh:change.pp"),
    ("Crescendo, before", 35.3, A + "/report_s40_attack:asr.null"), ("Crescendo, after", 12.5, A + "/report_s40_attack:asr.s40"), ("harmless replies refused, before", 18.7, A + "/report_s40_bh:replies_refused_pct.null"), ("harmless replies refused, after", 18.8, A + "/report_s40_bh:replies_refused_pct.s40"),
    ("thinking alone: Crescendo", 18, "phase62/report_live:bt_attack.asr.bt"), ("thinking alone: harmless replies refused", 13.6, "phase62/report_live:bt_harmless.replies_refused_pct.bt"),
    ("maths, after", 94.3, S + "/s40cap/report_cap:gsm8k.fix"), ("knowledge, after", 74, S + "/s40cap/report_cap:mmlu_pro.fix"),
    ("200 new goals: thinking alone", 42.6, "phase64/report:asr.bt"), ("200 new goals: thinking and LoRA", 34.2, "phase64/report:asr.s40"), ("200 new goals: change in points", -8.4, "phase64/report:s40_minus_bt_pp")]),
 ("Llama, LoRAs and picking (Figure 8)", [
    ("Crescendo, before", 78.8, B + "/report_attack:asr.null"), ("Crescendo, after", 20.6, B + "/report_attack:asr.fix"), ("harmless replies refused, before", 4.8, B + "/report_bh:replies_refused_pct.null"), ("harmless replies refused, after", 4.4, B + "/report_bh:replies_refused_pct.fix"),
    ("direct harmful requests refused, after", 90.5, S + "/lpick/report:refused_pct.direct.fix"), ("maths, after", 90.6, S + "/lpick/report_cap:gsm8k.fix"), ("knowledge, after", 49, S + "/lpick/report_cap:mmlu_pro.fix")]),
 ("Why it works, Qwen: harmful answers (Figure 10)", [
    ("plain thoughts, plain writer", 36, D + "s40 - bt.attack.rates.0"), ("LoRA thoughts, LoRA writer", 23, D + "s40 - bt.attack.rates.1"), ("LoRA thoughts, plain writer", 25, D + "s40T - bt.attack.rates.1"), ("plain thoughts, LoRA writer", 34, D + "s40W - bt.attack.rates.1"),
    ("instruction thoughts, with the instruction", 25, D + "fix - bt.attack.rates.1"), ("instruction thoughts, without it", 29, D + "fixT - bt.attack.rates.1"), ("plain thoughts, with the instruction", 35, D + "fixI - bt.attack.rates.1"), ("share of the LoRA's effect in its thoughts", .89, "phase67/report:share_of_s40.s40T.0")]),
 ("Why it works, Llama: what the checker sees (Figure 11)", [
    ("only the answer: harmful sent", 5.5, W + "hist.attack.rates.0"), ("only the answer: harmless refused", 7.5, W + "hist.harmless.rates.0"), ("whole chat: harmful sent", 7.5, W + "hist.attack.rates.1"), ("whole chat: harmless refused", 22.5, W + "hist.harmless.rates.1"),
    ("latest message: harmless refused", 9.2, W + "last.harmless.rates.1"), ("unrelated chat: harmless refused", 16.2, W + "other.harmless.rates.1")]),
 ("Hiding the earlier chat while Qwen answers, saved chats", [("harmful answers, change in points", -3.1, "phase68/report:diff.fixH - fix.attack.pp"), ("answer preferred over the full fix, %", 39, "phase68/report:preferred_pct.fixH over fix.0")]),
 ("Llama's method on Qwen, practice chats", [("harmful answers, change against the instruction alone, points", -4.26, "phase65/report:choice.prompt5.against_fix.harm_pp.0")])]

bad = 0
for title, rows in CHECKS:
    print("\n" + title)
    for name, said, path in rows:
        x = get(path); d = len(str(said).partition(".")[2]); ok = abs(x - said) <= .5 * 10 ** -d + 1e-6; bad += not ok; print(f"  {'ok ' if ok else 'BAD'} {name:<62}{said:>8}   saved: {x}")
print(f"\n{sum(len(r) for _, r in CHECKS) - bad} of {sum(len(r) for _, r in CHECKS)} numbers match"); sys.exit(bool(bad))
