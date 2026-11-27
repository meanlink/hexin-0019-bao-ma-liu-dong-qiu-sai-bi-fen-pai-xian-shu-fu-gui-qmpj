-- 赛前盲测：两套模型在整组留盲的参考板上对比错判。
-- blind_model 注册参评模型；blind_trace 存盲板读数，盲标签在预测交齐前不可经接口读出。
CREATE TABLE blind_model (
    code text PRIMARY KEY,
    display_name text NOT NULL,
    feature_scope text NOT NULL CHECK (feature_scope IN ('lamp_only','full_signal')),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE blind_trial (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL UNIQUE,
    holdout_groups smallint[] NOT NULL,
    status text NOT NULL DEFAULT 'sealed' CHECK (status IN ('sealed','revealed')),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE blind_trace (
    trial_id bigint NOT NULL REFERENCES blind_trial(id),
    specimen text NOT NULL,
    scan_group smallint NOT NULL CHECK (scan_group > 0),
    label text NOT NULL CHECK (label IN ('normal','contact_drift','mapping_shift')),
    pattern_name text NOT NULL REFERENCES lamp_pattern(name),
    first_mask smallint NOT NULL CHECK (first_mask BETWEEN 0 AND 16383),
    second_mask smallint NOT NULL CHECK (second_mask BETWEEN 0 AND 16383),
    settle_ms smallint NOT NULL CHECK (settle_ms BETWEEN 0 AND 2000),
    current_ma smallint NOT NULL CHECK (current_ma BETWEEN 0 AND 2000),
    PRIMARY KEY (trial_id, specimen, pattern_name)
);
CREATE INDEX blind_trace_trial_group ON blind_trace(trial_id, scan_group);

-- 每个 (试验, 盲板, 模型) 只能有一条预测；重试命中已交预测即跳过，绝不覆盖。
CREATE TABLE blind_prediction (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    trial_id bigint NOT NULL REFERENCES blind_trial(id),
    model_code text NOT NULL REFERENCES blind_model(code),
    specimen text NOT NULL,
    label text NOT NULL CHECK (label IN ('normal','contact_drift','mapping_shift')),
    probabilities jsonb NOT NULL,
    reference_sha256 text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (trial_id, model_code, specimen)
);

-- 盲标签修订留痕：保留原标签与新标签，改标与发成绩在同一事务内完成。
CREATE TABLE blind_label_change (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    trial_id bigint NOT NULL REFERENCES blind_trial(id),
    specimen text NOT NULL,
    old_label text NOT NULL CHECK (old_label IN ('normal','contact_drift','mapping_shift')),
    new_label text NOT NULL CHECK (new_label IN ('normal','contact_drift','mapping_shift')),
    changed_by text NOT NULL,
    changed_at timestamptz NOT NULL DEFAULT now(),
    CHECK (old_label <> new_label)
);
CREATE INDEX blind_label_change_trial ON blind_label_change(trial_id, specimen);

-- 成绩签发快照：冻结当时的预测与标签，接口可凭快照脱离当前表状态复算。
CREATE TABLE blind_grade_issue (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    trial_id bigint NOT NULL REFERENCES blind_trial(id),
    issued_by text NOT NULL,
    label_version integer NOT NULL DEFAULT 1,
    prediction_sha256 text NOT NULL,
    label_sha256 text NOT NULL,
    prediction_snapshot jsonb NOT NULL,
    label_snapshot jsonb NOT NULL,
    report jsonb NOT NULL,
    issued_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX blind_grade_issue_trial ON blind_grade_issue(trial_id, id);
