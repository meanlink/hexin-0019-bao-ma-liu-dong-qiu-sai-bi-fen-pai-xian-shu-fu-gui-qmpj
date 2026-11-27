"""端到端验证（python -I verify/run_verify.py）。

覆盖赛前约定的每条规则：
R1 整组隔离：盲组只出现在盲表，训练包按 scan_group 整组剔除。
R2 交齐才揭标签：未交齐时取标签 403、状态保持 sealed。
R3 断点续跑 + 重试不覆盖：中断后已交预测保留，续跑只补缺口，再跑全部 skipped。
R4 改标与发成绩同事务：改标先落定，原预测按新标签重算，留痕含旧标签。
R5 成绩按签发快照复算：后续再改标不影响历史签发，复算逐位一致。
另输出两套模型各自的错判类别对比。
"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lumicode_verify.engine import BLIND_GROUPS, DomainError, Engine  # noqa: E402
from lumicode_verify import grading  # noqa: E402

PASS, FAIL = "PASS", "FAIL"
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"[{PASS if cond else FAIL}] {name}" + (f" — {detail}" if detail else ""))


def expect_error(name, fn, status):
    try:
        fn()
        check(name, False, "应当抛错但没有")
    except DomainError as exc:
        check(name, exc.status == status, f"status={exc.status} {exc.detail}")


def main():
    eng = Engine()

    # ---------- R1 整组隔离 ----------
    blind_groups = set(BLIND_GROUPS)
    train_groups = {row["scan_group"] for row in eng.reference}
    check("R1a 留盲整组与训练组零重叠", train_groups.isdisjoint(blind_groups),
          f"train={sorted(train_groups)} blind={sorted(blind_groups)}")
    pack = eng.training_pack(list(BLIND_GROUPS))
    pack_groups = {p[2] for p in pack}
    check("R1b 训练包剔除全部留盲整组", pack_groups.isdisjoint(blind_groups),
          f"训练标本={len(pack)}")
    blind_specs = eng._blind_specimens()
    check("R1c 盲板全部来自留盲整组",
          {s[2] for s in blind_specs} <= blind_groups,
          f"盲板数={len(blind_specs)}")

    # ---------- R2 交齐前密封 ----------
    check("R2a 初始状态 sealed", eng._status() == "sealed")
    expect_error("R2b 未交齐取标签被拒", eng.label_guard, 403)
    expect_error("R2c 未交齐揭标签被拒", eng.reveal, 403)
    expect_error("R2d 未交齐发成绩被拒", lambda: eng.issue("admin"), 409)

    # ---------- R3 断点续跑、重试不覆盖 ----------
    total = eng.progress()["specimens"] * 2  # 两套模型
    first = eng.run_predictions(fail_after=5)
    check("R3a 中断被识别", first["interrupted"] is True)
    after_interrupt = sum(eng.progress()["submitted"].values())
    check("R3b 中断时已交预测持久化保留", after_interrupt == 5, f"已交={after_interrupt}")

    second = eng.run_predictions()  # 进程重启后续跑
    check("R3c 续跑补齐缺口且标记完成", second["interrupted"] is False
          and second["progress"]["complete"] is True)
    after_resume = sum(eng.progress()["submitted"].values())
    check("R3d 续跑后预测总数正确", after_resume == total, f"{after_resume}/{total}")
    check("R3e 续跑只新增不覆盖", second["new_predictions"] == total - 5
          and second["already_submitted"] == 5,
          f"new={second['new_predictions']} skipped={second['already_submitted']}")

    # 续跑完成后冻结全部预测，再显式重试，验证重试绝不改写任何一条
    frozen = {
        (m, s): v for m, guesses in eng.current_predictions().items() for s, v in guesses.items()
    }
    third = eng.run_predictions()  # 显式重试
    check("R3f 重试全部命中已交、零新增零覆盖",
          third["new_predictions"] == 0 and third["already_submitted"] == total)
    refrozen = {
        (m, s): v for m, guesses in eng.current_predictions().items() for s, v in guesses.items()
    }
    check("R3g 重试后每条预测与首次完全一致", frozen == refrozen)

    # ---------- 揭标签 ----------
    rev = eng.reveal()
    check("R2e 交齐后成功揭标签", rev["status"] == "revealed" and eng._status() == "revealed")
    truths = eng.truths()
    check("R2f 揭盲后可读全部盲标签", len(truths) == eng.progress()["specimens"])

    # ---------- 模型错判对比（首份成绩） ----------
    issue1 = eng.issue("monitor")
    r1 = issue1["report"]["models"]
    print("\n=== 首份成绩：两套模型各判错什么 ===")
    for code in ("lamp_only", "full_signal"):
        pc = r1[code]["per_class"]
        print(f"\n[{code}] 总错判={r1[code]['errors']} 准确率={r1[code]['accuracy']}")
        print("  混淆矩阵(行=真实,列=预测 normal/contact_drift/mapping_shift):")
        for row in r1[code]["confusion_matrix"]:
            print("   ", row)
        for label, stat in pc.items():
            if stat["errors"]:
                print(f"  {label}: 错 {stat['errors']}/{stat['support']} 错成 {stat['confused_as']}")
    print(f"\n两模型结论不一致标本数: {len(issue1['report']['model_disagreement'])}")
    check("成绩含两套模型口径", set(r1) == {"lamp_only", "full_signal"})

    # ---------- R5 快照复算（先验证首份） ----------
    rec1 = eng.recompute(issue1["issue_id"])
    check("R5a 首份成绩按快照复算逐位一致", rec1["report_matches_issuance"]
          and rec1["prediction_sha_match"] and rec1["label_sha_match"])

    # ---------- R4 改标 + 发成绩同事务 ----------
    # 找一个当前预测与真值不同的标本；若模型全对，则任取首个标本演示改标流程
    preds = eng.current_predictions()
    mismatched = [s for s in sorted(truths)
                  if preds["lamp_only"].get(s) != truths[s]
                  or preds["full_signal"].get(s) != truths[s]]
    target = mismatched[0] if mismatched else sorted(truths)[0]
    old_label = truths[target]
    new_label = next(l for l in grading.LABELS if l != old_label)
    before_preds = {k: dict(v) for k, v in preds.items()}
    issue2 = eng.relabel_and_issue(target, new_label, "monitor")
    check("R4a 改标签与发成绩同事务返回新签发", issue2["label_version"] == 2)
    check("R4b 新标签已落定", eng.truths()[target] == new_label)
    # 原预测未被改动
    check("R4c 改标后原预测保持不变（用原预测重算）",
          before_preds == eng.current_predictions())
    change = eng.conn.execute(
        "SELECT * FROM blind_label_change WHERE specimen=? ORDER BY id DESC LIMIT 1", (target,)
    ).fetchone()
    check("R4d 改标留痕保留旧标签",
          change["old_label"] == old_label and change["new_label"] == new_label)

    # 用原预测 + 新标签手工复算，与签发报告一致
    manual = grading.build_report(eng.current_predictions(), eng.truths())
    check("R4e 签发报告=原预测按新标签重算", manual == issue2["report"])

    # ---------- R5 历史签发不受后续改标影响 ----------
    rec1_again = eng.recompute(issue1["issue_id"])
    check("R5b 改标后历史签发仍按旧快照复算且逐位一致",
          rec1_again["report_matches_issuance"]
          and digest_of(rec1_again["report"]) == digest_of(issue1["report"]))
    rec2 = eng.recompute(issue2["issue_id"])
    check("R5c 第二份成绩按新快照复算一致", rec2["report_matches_issuance"])
    check("R5d 两份成绩标签快照哈希不同（标签确已变更）",
          issue1["label_sha256"] != issue2["label_sha256"])
    check("R5e 两份成绩预测快照哈希相同（预测从未改动）",
          issue1["prediction_sha256"] == issue2["prediction_sha256"])

    # 同标签改标应被拒
    expect_error("R4f 改成相同标签被拒",
                 lambda: eng.relabel_and_issue(target, new_label, "monitor"), 409)

    # ---------- 汇总 ----------
    failed = [n for n, ok, _ in results if not ok]
    print(f"\n================ 汇总: {len(results) - len(failed)}/{len(results)} 通过 ================")
    if failed:
        print("失败项:", failed)
        return 1
    print("全部规则验证通过")
    return 0


def digest_of(value):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
