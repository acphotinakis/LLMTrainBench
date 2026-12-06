"""Standalone dashboard: python -m streamlit run ui/financial_dashboard.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import cast

# Streamlit executes this file with ui/ on sys.path, including outside the repo cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

from ui.financial_results import (
    DEFAULT_RUN,
    RESULTS_ROOT,
    direct_comparison_rows,
    discover_tests,
    infer_size_label,
    load_collection,
    load_training_runs,
    paired_changes,
    paired_passage_deltas,
    paired_questions,
    qa_by_category,
    qa_transition_summary,
)

METRICS = {
    'qa_accuracy': 'QA accuracy · higher is better',
    'normalized_amount_accuracy': 'Normalized amount accuracy · higher is better',
    'format_compliance': 'Format compliance · higher is better',
    'bits_per_byte': 'Bits per byte · lower is better',
    'seconds': 'Evaluation seconds · lower is better',
    'peak_allocated_gib': 'Peak allocated GiB · lower is better',
}
MODE_COLOR = alt.Scale(domain=['baseline', 'adapted'], range=['#92a6b8', '#16a085'])


def comparison_chart(frame: pd.DataFrame, metric: str) -> alt.Chart:
    frame = frame.copy()
    frame['configuration'] = frame['model']
    if frame.duplicated(['model', 'mode']).any() and 'model_id' in frame:
        frame['configuration'] = (frame['model'].astype(str) + ' · ' + frame['model_id'].astype(str)
                                  + ' · ' + frame['dtype'].astype(str))
        if 'protocol_id' in frame:
            frame['configuration'] += ' · ' + frame['protocol_id'].fillna('legacy').astype(str)
        if 'checkpoint_choice' in frame:
            frame['configuration'] += ' · ' + frame['checkpoint_choice'].fillna('unknown weights').astype(str)
        if 'test' in frame:
            frame['configuration'] += ' · ' + frame['test'].astype(str)
    base = alt.Chart(frame).encode(
        x=alt.X('configuration:N', title=None), xOffset='mode:N',
        y=alt.Y(f'{metric}:Q', title=METRICS[metric], scale=alt.Scale(zero=True),
                axis=alt.Axis(format='.0%') if metric in ('qa_accuracy', 'normalized_amount_accuracy', 'format_compliance') else alt.Axis()),
        color=alt.Color('mode:N', scale=MODE_COLOR, title='Configuration'),
        tooltip=['model:N', 'mode:N', alt.Tooltip(f'{metric}:Q', format='.3f')],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
    if metric in ('qa_accuracy', 'normalized_amount_accuracy', 'format_compliance'):
        return (bars + base.mark_text(dy=-8).encode(text=alt.Text(f'{metric}:Q', format='.0%'))).properties(height=290)
    return bars.properties(height=290)


def main() -> None:
    st.set_page_config(page_title='Financial pilot · Evaluation', page_icon='📊', layout='wide')
    st.title('Financial pilot evaluation')
    st.caption('Baseline → adaptation · Financial text modeling and literal amount extraction')
    st.caption('Scratch runs compare random initialization with trained weights; pretrained runs compare the base model with its adapter. Unavailable CUDA memory measurements are left blank.')
    run_paths = discover_tests()
    if not run_paths:
        st.error(f'No saved comparison.json files found under {RESULTS_ROOT} or experiments/*/evaluations/.')
        return
    def experiment_name(path):
        if path.parent.parent.name == 'evaluations' and path.parent.parent.parent.parent.name == 'experiments':
            return path.parent.parent.parent.name
        return 'Legacy results'

    experiments = sorted({experiment_name(path) for path in run_paths})
    experiment = st.sidebar.selectbox('Experiment', ['All experiments and legacy', *experiments], key='results_experiment')
    if experiment != 'All experiments and legacy':
        run_paths = [path for path in run_paths if experiment_name(path) == experiment]
    tests = {str(p.relative_to(RESULTS_ROOT)) if p.is_relative_to(RESULTS_ROOT) else str(p): p for p in run_paths}
    default = str(DEFAULT_RUN.relative_to(RESULTS_ROOT)) if DEFAULT_RUN.is_relative_to(RESULTS_ROOT) else str(DEFAULT_RUN)
    options = list(tests) + ['All tests']
    repo_root = Path(__file__).resolve().parents[1]

    choice = st.sidebar.selectbox(
        "Evaluation test",
        options,
        index=options.index(default) if default in options else 0,
        key="evaluation_test",
        format_func=lambda value: (
            str(Path(value).relative_to(repo_root))
            if Path(value).is_absolute()
            and Path(value).is_relative_to(repo_root)
            else value
        ),
    )
    aggregate = choice == 'All tests'
    paths = run_paths if aggregate else [tests[choice]]
    st.sidebar.caption(f'{len(paths)} test folder(s) selected')
    data = load_collection(paths)
    if not data.rows:
        for issue in data.issues:
            st.error(issue)
        return
    for issue in data.issues:
        st.warning(issue)
    if aggregate:
        from ui.financial_results import comparison_groups
        groups = comparison_groups(data.rows)
        if len(groups) > 1:
            st.warning('Incompatible evaluations: suite or scoring-protocol identifiers differ. Direct pooling is disabled; select a compatible group.')
            labels = {f'{protocol} · suite {suite[:12]}': (suite, protocol) for suite, protocol in groups}
            group = st.selectbox('Compatible comparison group', ['Choose a group', *labels])
            if group == 'Choose a group':
                return
            data.rows = groups[labels[group]]
            allowed = {row['test'] for row in data.rows}
            data.qa = [row for row in data.qa if row['test'] in allowed]
            data.prose = [row for row in data.prose if row['test'] in allowed]
            data.config['tests'] = {key: value for key, value in data.config['tests'].items() if key in allowed}
        if any('protocol_id' not in row for row in data.rows):
            st.warning('Legacy evaluations lack a scoring-protocol identifier. View them individually; direct comparison cannot be verified.')
            if len({row['test'] for row in data.rows}) > 1:
                return
    models = sorted({r['model'] for r in data.rows})
    selected = st.sidebar.multiselect('Model families', models, default=models, key='models')
    modes = st.sidebar.multiselect('Configurations', ['baseline', 'adapted'], default=['baseline', 'adapted'], key='modes')
    st.sidebar.caption('All views follow these filters. Paired views require both configurations.')
    display_rows = direct_comparison_rows(data) if aggregate else data.rows
    frame = pd.DataFrame([r for r in display_rows if r['model'] in selected and r['mode'] in modes])
    if frame.empty:
        st.info('Select at least one model family and configuration.')
        return
    train_summaries, train_curves = load_training_runs(data.config)
    train_summary_df = pd.DataFrame([r for r in train_summaries if r['model'] in selected])
    if not train_summary_df.empty and 'missing_fields' in train_summary_df:
        incomplete = train_summary_df[train_summary_df.missing_fields.map(lambda value: bool(value) if isinstance(value, list) else False)]
        if not incomplete.empty:
            st.warning('Some training evidence is unavailable. Counts are not reconstructed from configured budgets.')
    if not train_summary_df.empty and 'test' in frame.columns and 'test' in train_summary_df.columns:
        merge_cols = [c for c in ('training_input_tokens', 'supervised_targets', 'optimizer_steps',
                                  'train_runtime_seconds', 'train_tokens_per_second', 'trainable_parameters')
                      if c in train_summary_df.columns]
        if merge_cols:
            frame = frame.merge(train_summary_df[['test', 'model', *merge_cols]].drop_duplicates(['test', 'model']),
                                on=['test', 'model'], how='left')
    st.warning('These extraction evaluations do not measure broad financial reasoning or establish statistical significance.')
    if aggregate:
        st.info('Compatible evaluations are shown separately. Different training sizes, attempts, and checkpoint choices are never averaged into one model score.')
        st.caption('Each row is one evaluation configuration. Adaptation deltas are calculated within each original test.')
    best_qa = frame.loc[frame.qa_accuracy.idxmax()]
    bpb_rows = frame.dropna(subset=['bits_per_byte'])
    best_bpb = bpb_rows.loc[bpb_rows.bits_per_byte.idxmin()] if not bpb_rows.empty else None
    cards = st.columns(4)
    cards[0].metric('Configurations shown', len(frame))
    cards[1].metric('Highest QA accuracy', f'{best_qa.qa_accuracy:.0%}')
    cards[1].caption(f'{best_qa.model} / {best_qa["mode"]} (ties possible)')
    cards[2].metric('Lowest bits per byte', f'{best_bpb.bits_per_byte:.3f}' if best_bpb is not None else 'Unavailable')
    cards[2].caption(f'{best_bpb.model} / {best_bpb["mode"]}' if best_bpb is not None else 'Complete passage samples required')
    cards[3].metric('Questions per configuration', ' / '.join(str(n) for n in sorted(frame.question_count.unique())))
    overview, adaptation, answers, prose, training_tab, provenance = st.tabs([
        'Overview', 'Adaptation impact', 'Answer explorer', 'Passage scores', 'Training cost', 'Protocol & provenance',
    ])
    with overview:
        left, right = st.columns(2)
        with left:
            qa_metric = st.selectbox('QA metric', [m for m in ('qa_accuracy', 'normalized_amount_accuracy', 'format_compliance') if m in frame], format_func=lambda m: METRICS[m])
            st.altair_chart(comparison_chart(frame, qa_metric), width='stretch')
            st.caption('Strict accuracy includes output formatting. Normalized accuracy tolerates missing USD markers and a final period, but rejects explanations, other currencies, and multiple amounts. Older reports have strict scores only.')
        with right:
            st.altair_chart(comparison_chart(frame, 'bits_per_byte'), width='stretch')
        st.subheader('Quality and resource comparison')
        columns = ['test', 'test_count', 'suite_count', 'model', 'model_id', 'mode', 'checkpoint_choice', 'protocol_id', 'qa_accuracy', 'qa_ci95_low', 'qa_ci95_high', 'normalized_amount_accuracy', 'normalized_ci95_low', 'normalized_ci95_high', 'format_compliance', 'bits_per_byte', 'seconds', 'peak_allocated_gib',
                   'model_parameters', 'document_count', 'question_count', 'dtype']
        st.dataframe(frame[[c for c in columns if c in frame]], hide_index=True, width='stretch',
                     column_config={'qa_accuracy': st.column_config.NumberColumn('QA accuracy', format='%.2f'),
                                    'seconds': 'Evaluation seconds', 'peak_allocated_gib': 'Peak allocated GiB'})
        st.caption('QA accuracy is a fraction (0–1). Seconds cover harness scoring after model loading; GiB is peak PyTorch CUDA allocation. Neither is training cost or controlled inference throughput.')
        st.download_button('Download filtered comparison CSV', frame.to_csv(index=False), 'financial_comparison.csv', 'text/csv')
        resource = st.selectbox('Resource metric', ['seconds', 'peak_allocated_gib'], format_func=lambda key: METRICS[key])
        st.altair_chart(comparison_chart(frame, resource), width='stretch')

        st.subheader('Quality vs. cost Pareto scatter')
        x_options = [c for c in ('model_parameters', 'peak_allocated_gib', 'seconds', 'training_input_tokens', 'train_runtime_seconds')
                     if c in frame.columns and frame[c].notna().any()]
        y_options = [c for c in ('bits_per_byte', 'qa_accuracy') if c in frame.columns and frame[c].notna().any()]
        if x_options and y_options:
            p_col1, p_col2 = st.columns(2)
            pareto_y = p_col1.selectbox('Quality metric', y_options, format_func=lambda k: METRICS[k], key='pareto_y')
            pareto_x = p_col2.selectbox('Cost / scale metric', x_options, key='pareto_x')
            pareto_df = frame.dropna(subset=[pareto_x, pareto_y])
            if not pareto_df.empty:
                x_scale = alt.Scale(type='log') if pareto_x == 'model_parameters' and (pareto_df[pareto_x] > 0).all() else alt.Scale()
                pareto_chart = alt.Chart(pareto_df).mark_circle(size=120).encode(
                    x=alt.X(f'{pareto_x}:Q', scale=x_scale, title=pareto_x),
                    y=alt.Y(f'{pareto_y}:Q', title=METRICS[pareto_y]),
                    color=alt.Color('model:N', title='Model'),
                    shape=alt.Shape('mode:N', title='Mode'),
                    tooltip=['model:N', 'mode:N', alt.Tooltip(f'{pareto_x}:Q', format=',.2f'), alt.Tooltip(f'{pareto_y}:Q', format='.3f')],
                ).properties(height=280)
                st.altair_chart(pareto_chart, width='stretch')

        raw_df = pd.DataFrame([r for r in data.rows if r['model'] in selected and r['mode'] in modes])
        if not raw_df.empty and 'test' in raw_df.columns:
            raw_df['size'] = raw_df['test'].map(infer_size_label)
            scale_df = raw_df.dropna(subset=['size'])
            if scale_df['size'].nunique() > 1:
                st.subheader('Data-scaling curves (small → medium → large)')
                scale_metric = st.selectbox('Scaling metric', ['bits_per_byte', 'qa_accuracy'],
                                            format_func=lambda k: METRICS[k], key='scale_metric')
                scale_chart = alt.Chart(scale_df.dropna(subset=[scale_metric])).mark_line(point=True).encode(
                    x=alt.X('size:N', sort=['small', 'medium', 'large'], title='Dataset scale'),
                    y=alt.Y(f'{scale_metric}:Q', title=METRICS[scale_metric]),
                    color=alt.Color('model:N', title='Model'),
                    strokeDash=alt.StrokeDash('mode:N', sort=['adapted', 'baseline'], title='Configuration'),
                    tooltip=['model:N', 'mode:N', 'size:N', alt.Tooltip(f'{scale_metric}:Q', format='.3f')],
                ).properties(height=280)
                st.altair_chart(scale_chart, width='stretch')

    with adaptation:
        changes = pd.DataFrame(paired_changes([r for r in data.rows if r['model'] in selected and r['mode'] in modes]))
        if changes.empty:
            st.info('Select baseline and adapted configurations from a matching suite to see paired changes.')
        else:
            st.caption('Changes are adapted minus baseline. Positive QA percentage points and negative bits-per-byte changes indicate improvement.')
            for metric, title in [('qa_change_pp', 'QA accuracy change (percentage points)'), ('bpb_change', 'Bits-per-byte change')]:
                chart = alt.Chart(changes).mark_bar().encode(
                    x=alt.X('model:N', title=None), xOffset='test:N', y=alt.Y(f'{metric}:Q', title=title),
                    color=alt.condition(f'datum.{metric} {">=" if metric == "qa_change_pp" else "<="} 0', alt.value('#16a085'), alt.value('#c0392b')),
                    tooltip=['test:N', 'model:N', alt.Tooltip(f'{metric}:Q', format='.3f')],
                ).properties(height=230)
                st.altair_chart(chart, width='stretch')
            st.dataframe(changes, hide_index=True, width='stretch')
            st.caption('BPB reduction (%) = 100 × (baseline − adapted) / baseline. No aggregate winner is computed across these different metrics.')

        qa_filtered = [r for r in data.qa if r['model'] in selected and r['mode'] in modes]
        error_rows = [r for r in qa_filtered if 'error_category' in r]
        if error_rows:
            st.subheader('QA error categories')
            st.dataframe(pd.DataFrame(error_rows).groupby(['test', 'model', 'mode', 'error_category'], dropna=False).size().reset_index(name='questions'), hide_index=True)
        st.caption('New protocols include 95% Wilson accuracy intervals and paired question-bootstrap change intervals in the comparison tables. These describe this extraction suite, not broad financial reasoning; correlated passages can make question-level intervals optimistic.')
        transitions = pd.DataFrame(qa_transition_summary(qa_filtered))
        if not transitions.empty:
            st.subheader('QA outcome transitions (baseline → adapted)')
            long_trans = transitions.melt(
                id_vars=[c for c in ('test', 'model', 'net_flips', 'total') if c in transitions.columns],
                value_vars=['Improved', 'Both correct', 'Both incorrect', 'Regressed'],
                var_name='outcome', value_name='count',
            )
            trans_chart = alt.Chart(long_trans).mark_bar().encode(
                y=alt.Y('model:N', title=None),
                x=alt.X('count:Q', stack='normalize', title='Share of questions', axis=alt.Axis(format='.0%')),
                color=alt.Color('outcome:N', scale=alt.Scale(
                    domain=['Improved', 'Both correct', 'Both incorrect', 'Regressed'],
                    range=['#16a085', '#7f8c8d', '#bdc3c7', '#c0392b'],
                ), title='Outcome'),
                tooltip=['model:N', 'outcome:N', 'count:Q'],
            ).properties(height=200)
            st.altair_chart(trans_chart, width='stretch')
            st.dataframe(transitions, hide_index=True, width='stretch')

        cat_rows = pd.DataFrame(qa_by_category(qa_filtered))
        if not cat_rows.empty:
            st.subheader('Category × Model QA heatmap')
            cat_metric = st.selectbox('Category metric', ['qa_accuracy', 'qa_change_pp'], key='cat_metric')
            heat_df = cat_rows.dropna(subset=[cat_metric])
            if cat_metric == 'qa_change_pp':
                heat_df = heat_df[heat_df['mode'] == 'adapted']
            else:
                heat_df = heat_df.assign(model_mode=heat_df['model'] + ' (' + heat_df['mode'] + ')')
            x_col = 'model:N' if cat_metric == 'qa_change_pp' else 'model_mode:N'
            if not heat_df.empty:
                heatmap = alt.Chart(heat_df).mark_rect().encode(
                    x=alt.X(x_col, title=None),
                    y=alt.Y('category:N', title='Question category'),
                    color=alt.Color(f'{cat_metric}:Q', title=cat_metric,
                                    scale=alt.Scale(scheme='redyellowgreen')),
                    tooltip=['model:N', 'mode:N', 'category:N', 'question_count:Q', alt.Tooltip(f'{cat_metric}:Q', format='.2f')],
                ).properties(height=max(180, 28 * heat_df['category'].nunique()))
                st.altair_chart(heatmap, width='stretch')

    with answers:
        st.caption('Saved whole-response scores are preserved. Numeric scales normalize, but currency, units, and extra explanation can change correctness. Raw output is shown with whitespace intact.')
        model = st.selectbox('Inspect model', selected, key='question_model')
        answer_test = st.selectbox('Answer test', list(data.config['tests']), key='answer_test')
        samples = [r for r in data.qa if r['mode'] in modes and r['test'] == answer_test]
        pairs = paired_questions(samples, str(model))
        transition = st.selectbox('Answer outcome', ['All', 'Improved', 'Regressed', 'Both correct', 'Both incorrect', 'Unpaired'], key='transition')
        query = st.text_input('Search question, passage, reference, or response')
        matching = [p for p in pairs if (transition == 'All' or p['transition'] == transition)
                    and query.casefold() in json.dumps(p, ensure_ascii=False).casefold()]
        st.caption(f'{len(matching)} matching questions')
        if matching:
            st.dataframe(pd.DataFrame(matching)[['id', 'transition', 'baseline_correct', 'adapted_correct', 'baseline_response', 'adapted_response']], hide_index=True, width='stretch')
            question_id = st.selectbox('Question', [p['id'] for p in matching])
            question = next(p for p in matching if p['id'] == question_id)
            st.text(question['question'])
            st.text(question['context'])
            st.write('Accepted answers:', question['answers'])
            for col, mode in zip(st.columns(2), ['baseline', 'adapted']):
                with col:
                    st.subheader(mode.capitalize())
                    score = question[f'{mode}_correct']
                    st.caption('Missing' if score is None else 'Correct' if score else 'Incorrect')
                    response = question[f'{mode}_response']
                    st.code(response if response is not None else '(No saved response)', language=None)
            st.download_button('Download matching answers', json.dumps(matching, indent=2, ensure_ascii=False), 'financial_answers.json', 'application/json')
        else:
            st.info('No questions match these filters, or saved samples are unavailable.')
    with prose:
        st.caption('Per-passage BPB = −log likelihood / (UTF-8 bytes × ln 2). The headline BPB weights by byte count; it is not the arithmetic mean of passage scores.')
        passage_test = st.selectbox('Passage test', list(data.config['tests']), key='passage_test')
        passages = pd.DataFrame([r for r in data.prose if r['model'] in selected and r['mode'] in modes and r['test'] == passage_test])
        if passages.empty:
            st.info('No saved passage scores are available.')
        else:
            deltas_df = pd.DataFrame(paired_passage_deltas(
                [r for r in data.prose if r['model'] in selected and r['test'] == passage_test]
            ))
            if not deltas_df.empty:
                st.subheader('Per-passage BPB delta distribution (adapted − baseline)')
                box = alt.Chart(deltas_df).mark_boxplot(extent='min-max', size=36).encode(
                    x=alt.X('model:N', title=None),
                    y=alt.Y('bpb_change:Q', title='BPB change (negative is better)'),
                    color=alt.Color('model:N', legend=None),
                )
                points = alt.Chart(deltas_df).mark_circle(size=45, opacity=0.65).encode(
                    x=alt.X('model:N', title=None),
                    y=alt.Y('bpb_change:Q'),
                    color=alt.Color('model:N', legend=None),
                    tooltip=['model:N', 'id:N', alt.Tooltip('baseline_bpb:Q', format='.3f'),
                             alt.Tooltip('adapted_bpb:Q', format='.3f'), alt.Tooltip('bpb_change:Q', format='.3f')],
                )
                st.altair_chart((box + points).properties(height=260), width='stretch')

            st.dataframe(passages.drop(columns=['text']), hide_index=True, width='stretch')
            passage_id = st.selectbox('Inspect passage', sorted(passages.id.unique()))
            st.text(passages[passages.id == passage_id].iloc[0]['text'])
            st.altair_chart(comparison_chart(cast(pd.DataFrame, passages.loc[passages.id == passage_id]), 'bits_per_byte'), width='stretch')
    with training_tab:
        st.caption('Training cost, throughput, and loss curves loaded from run_dir artifacts linked in evaluation_config.json.')
        if train_summary_df.empty:
            st.info('No local training run directories were found for the selected evaluation.')
        else:
            st.subheader('Training cost and throughput')
            st.dataframe(train_summary_df, hide_index=True, width='stretch')
        curves_df = pd.DataFrame([r for r in train_curves if r['model'] in selected])
        if not curves_df.empty:
            st.subheader('Training & validation loss curves')
            x_axis = st.selectbox('Loss x-axis', [c for c in ('step', 'training_input_tokens') if c in curves_df.columns and curves_df[c].notna().any()], key='loss_x')
            loss_long = curves_df.melt(
                id_vars=[c for c in ('test', 'model', x_axis) if c in curves_df.columns],
                value_vars=['loss', 'eval_loss'],
                var_name='split', value_name='loss_value',
            ).dropna(subset=['loss_value', x_axis])
            if not loss_long.empty:
                loss_chart = alt.Chart(loss_long).mark_line(point=True).encode(
                    x=alt.X(f'{x_axis}:Q', title=x_axis),
                    y=alt.Y('loss_value:Q', title='Loss'),
                    color=alt.Color('model:N', title='Model'),
                    strokeDash=alt.StrokeDash('split:N', title='Split'),
                    detail='test:N',
                    tooltip=['test:N', 'model:N', 'split:N', alt.Tooltip(f'{x_axis}:Q', format=',.0f'), alt.Tooltip('loss_value:Q', format='.4f')],
                ).properties(height=300)
                st.altair_chart(loss_chart, width='stretch')            
    with provenance:
        st.write('This pilot uses greedy generation without a chat template. The exact context, scoring protocol, and shared-suite audit are recorded below. Different tokenizers affect rolling windows; model sizes and training recipes differ.')
        st.write('Training/validation exact document hashes were excluded when building the frozen suite. Near duplicates and contamination from original base-model pretraining are not ruled out.')
        provenance_test = st.selectbox('Provenance test', list(data.config['tests']))
        config = data.config['tests'][provenance_test]
        if config.get('note'):
            st.info(config['note'])
        st.caption('The evaluation GPU below is distinct from GPUs recorded for training each adapter.')
        st.json({k: v for k, v in config.items() if k != 'runs'})
        for run_config in config.get('runs', []):
            if run_config.get('label') in selected:
                with st.expander(f"{run_config['label']} · training configuration and artifact hashes"):
                    st.json(run_config)
        st.download_button('Download evaluation configuration', json.dumps(data.config, indent=2), 'evaluation_config.json', 'application/json')


if __name__ == '__main__':
    main()
