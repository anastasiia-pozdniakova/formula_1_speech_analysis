import html
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from concordance import get_site_examples

DATA = Path(os.environ.get('SITE_DATA', Path(__file__).parent / 'site_data'))

st.set_page_config(page_title='Языковой портрет гонщика F1', page_icon='🏎️', layout='wide')

# словари интерфейса
MODES = {'Весь канал': 'all', 'Только гонщик': 'D', 'Только инженер': 'E'}
MODE_COLS = {
    'all': dict(words='words', tier='tier_total', wby='words_by_year', tby='tier_by_year'),
    'D': dict(words='words_D', tier='tier_D', wby='words_by_year_D', tby='tier_by_year_D'),
    'E': dict(words='words_E', tier='tier_E', wby='words_by_year_E', tby='tier_by_year_E'),
}
TIER_TEXT = {
    'ok': ':green[● данных достаточно]',
    'low': ':orange[● данных мало, статистика приблизительная]',
    'insufficient': ':red[● данных недостаточно]',
}
ROLE = {'D': 'гонщик', 'E': 'инженер'}
POS_RU = {'NOUN': 'существительное', 'VERB': 'глагол', 'ADJ': 'прилагательное', 'ADV': 'наречие',
          'PROPN': 'имя собственное', 'INTJ': 'междометие', 'NUM': 'числительное', 'ADP': 'предлог',
          'PRON': 'местоимение', 'AUX': 'вспомогательный глагол', 'DET': 'артикль/определитель',
          'PART': 'частица', 'CCONJ': 'союз', 'SCONJ': 'союз', 'X': 'другое'}
CATEGORIES = {'driver': 'Гонщики', 'team': 'Команды', 'track': 'Трассы', 'tyre': 'Шины',
              'concept': 'Понятия (DRS, undercut, safety car...)', 'org': 'Организации',
              'person_other': 'Другие люди (определены автоматически, возможны ошибки)'}
RELATION_RU = {'teammate': 'партнёр по команде', 'rival': 'соперник', 'own_team': 'своя команда',
               'other_team': 'другая команда', 'unknown': 'не определено'}
MORPH_ROWS = [
    ('mean_sent_len', 'Средняя длина предложения, слов', '{:.1f}'),
    ('share_q', 'Доля вопросов', '{:.1%}'),
    ('share_excl', 'Доля восклицаний', '{:.1%}'),
    ('share_imper', 'Доля императивов («Box», «Push»)', '{:.1%}'),
    ('mattr', 'Разнообразие лексики (MATTR)', '{:.2f}'),
    ('past_share', 'Доля глаголов в прошедшем времени', '{:.1%}'),
    ('modal_per1000', 'Модальные глаголы на 1000 слов', '{:.1f}'),
    ('first_per1000', 'I / me / my на 1000 слов', '{:.1f}'),
    ('second_per1000', 'you / your на 1000 слов', '{:.1f}'),
    ('we_per1000', 'we / our на 1000 слов', '{:.1f}'),
]


# загрузка данных
if not (DATA / 'drivers.parquet').exists():
    st.error(f'Не найдена папка с данными: {DATA}. Положите рядом с app.py папку site_data '
             '(её создаёт тетрадь 06_export).')
    st.stop()


@st.cache_data(show_spinner=False)
def load(name):
    return pd.read_parquet(DATA / f'{name}.parquet')


@st.cache_data(show_spinner=False)
def load_manifest():
    return json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))


@st.cache_data(show_spinner=False)
def load_examples():
    if not (DATA / 'examples.parquet').exists():
        return None, None
    return load('examples'), load('example_sentences')


def year_map(s):
    if isinstance(s, str) and s:
        return {int(k): v for k, v in json.loads(s).items()}
    return {}


drivers = load('drivers').sort_values('rank').reset_index(drop=True)
manifest = load_manifest()
ws, cs, ms = load('word_stats'), load('colloc_stats'), load('mentions')
morph, fillers, selfm = load('morph_stats'), load('filler_stats'), load('self_mentions')


# вспомогательные функции
def show_table(df, **kw):
    st.dataframe(df, hide_index=True, width='stretch', **kw)


def show_plot(fig):
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=max(280, 22 * len(fig.data[0].y) + 80)
                      if fig.data and fig.data[0].orientation == 'h' else None)
    st.plotly_chart(fig, width='stretch')


def sel(df, driver_id, subset, scope, year, **extra):
    m = (df['driver_id'] == driver_id) & (df['scope'] == scope)
    if 'subset' in df.columns:
        m &= df['subset'] == subset
    if scope == 'year':
        m &= df['year'].eq(year).fillna(False).astype(bool)
    for k, v in extra.items():
        m &= df[k] == v
    return df[m]


def period_rows(df, mode, scope, year):
    m = df['scope'] == scope
    if 'subset' in df.columns:
        m &= df['subset'] == mode
    if scope == 'year':
        m &= df['year'].eq(year).fillna(False).astype(bool)
    return df[m]


def tier_of(row, mode, year):
    c = MODE_COLS[mode]
    if c['tier'] not in row.index:
        return 'ok', None
    if year is None:
        return row[c['tier']], row.get(c['words'])
    return (year_map(row.get(c['tby'])).get(year, 'insufficient'),
            year_map(row.get(c['wby'])).get(year, 0))


def esc(t):
    return html.escape(str(t))


def render_examples(kind, driver_id, item, mode, year, label):
    ex, ss = load_examples()
    if ex is None:
        st.info('Примеры в контексте не включены в эту версию сайта.')
        return
    df = get_site_examples(ex, ss, kind, driver_id, item, speaker=None if mode == 'all' else mode,
                           year=year, n=6)
    st.markdown(f'**Примеры в контексте: {esc(label)}**', unsafe_allow_html=True)
    if df.empty:
        st.caption('Для этого элемента примеров нет: показываются только самые частые, '
                   'и не больше определённой доли корпуса.')
        return
    for r in df.itertuples():
        prev = f'<span style="color:gray">… {esc(r.prev)}</span><br>' if r.prev else ''
        nxt = f'<br><span style="color:gray">… {esc(r.next)}</span>' if r.next else ''
        st.markdown(
            f'<div style="margin-bottom:0.9rem"><small style="color:gray">{r.year} · {esc(r.grand_prix)} · '
            f'{ROLE.get(r.speaker, r.speaker)}</small><br>{prev}'
            f'{esc(r.left)}<mark>{esc(r.kw)}</mark>{esc(r.right)}{nxt}</div>',
            unsafe_allow_html=True)
    st.caption(f'Всего вхождений в корпусе: {int(df["total"].iloc[0])}. '
               'Показаны сохранённые примеры (до двух на говорящего).')


def ranking(df, item_col, id_col, kind, cols, chart_col, chart_title, key, driver_id, mode, year, n_chart=20, n_pick=40):
    show_table(df[list(cols)].rename(columns=cols))
    top = df.head(n_chart).iloc[::-1]
    fig = px.bar(top, x=chart_col, y=item_col, orientation='h', title=chart_title)
    fig.update_yaxes(title=None)
    show_plot(fig)
    options = df[id_col].head(n_pick).tolist()
    names = dict(zip(df[id_col], df[item_col]))
    choice = st.selectbox('Показать примеры в контексте для…', options, format_func=lambda x: names[x], key=key)
    if choice:
        render_examples(kind, driver_id, choice, mode, year, names[choice])


# боковая панель
labels = {r.driver_id: f'{r.full_name} ({r.first_year}–{r.last_year})' for r in drivers.itertuples()}
ids = list(labels)
default = st.query_params.get('driver')
driver_id = st.sidebar.selectbox('Гонщик', ids, index=ids.index(default) if default in ids else 0,
                                 format_func=labels.get)
st.query_params['driver'] = driver_id
row = drivers[drivers['driver_id'] == driver_id].iloc[0]

mode_name = st.sidebar.radio('Чьи слова', list(MODES), help='Слова всего радиоканала гонщика, только гонщика '
                             'или только его инженера (говорящий определяется автоматически).')
mode = MODES[mode_name]

years_avail = sorted(year_map(row.get(MODE_COLS[mode]['wby'])), reverse=True)
period = st.sidebar.selectbox('Период', ['Вся карьера'] + years_avail)
year = None if period == 'Вся карьера' else int(period)
scope = 'career' if year is None else 'year'

tier, words_n = tier_of(row, mode, year)
st.sidebar.markdown('**Надёжность статистики**')
st.sidebar.markdown(TIER_TEXT.get(tier, tier))
if words_n is not None:
    st.sidebar.caption(f'Слов в выбранном режиме и периоде: {int(words_n):,}'.replace(',', ' '))
st.sidebar.caption(f'Данные собраны: {manifest["built"][:10]}')

#  шапка 
st.title(row['full_name'])
meta = [x for x in [row.get('country'), row.get('teams')] if isinstance(x, str) and x]
st.caption(' · '.join(meta) + (f' · {int(row["first_year"])}–{int(row["last_year"])}' if 'first_year' in row else ''))

if mode != 'all':
    acc = manifest['speaker_detection']['accuracy']
    st.info(f'Говорящий определяется автоматически по тексту (точность около {acc:.0%}), '
            'поэтому режимы «только гонщик» и «только инженер» ориентировочные.')
if tier == 'low':
    st.warning('Текста мало: слова, коллокации и особенности речи приблизительные.')
if tier == 'insufficient':
    st.error('Текста слишком мало для надёжной статистики: показаны только самые частые слова и примеры. '
             'Характерные слова, коллокации и стиль не рассчитываются.')

tabs = st.tabs(['Слова', 'Коллокации', 'Упоминания', 'Стиль речи', 'Сравнение', 'Об анализе'])

# слова
with tabs[0]:
    w = sel(ws, driver_id, mode, scope, year)
    if w.empty:
        st.info('Нет данных по словам для выбранного режима и периода.')
    else:
        c1, c2, c3 = st.columns(3)
        views = ['Самые частые'] + ([] if tier == 'insufficient' else ['Характерные для гонщика'])
        view = c1.radio('Что показать', views, horizontal=True, key='w_view',
                        help='Характерные: слова, которые гонщик говорит заметно чаще остальных (keyness).')
        pos_sel = c2.multiselect('Часть речи', sorted(w['pos_main'].dropna().unique()),
                                 format_func=lambda p: POS_RU.get(p, p), key='w_pos')
        min_n = c3.slider('Минимум вхождений', 2, 30, 3, key='w_min')
        w = w[w['n'] >= min_n]
        if pos_sel:
            w = w[w['pos_main'].isin(pos_sel)]
        w = w.assign(pos_ru=w['pos_main'].map(POS_RU).fillna(w['pos_main']))
        if view == 'Самые частые':
            w = w.sort_values('n', ascending=False)
            cols = {'lemma': 'Слово', 'pos_ru': 'Часть речи', 'n': 'Раз', 'per10k': 'На 10 000 слов'}
            ranking(w, 'lemma', 'lemma', 'word', cols, 'per10k', 'Частота на 10 000 слов', 'w_ex',
                    driver_id, mode, year)
        else:
            sig = st.checkbox('Только статистически значимые (G2 ≥ 3,84)', value=True, key='w_sig')
            k = w[(w['direction'] == 'over') & w['G2'].notna()]
            if sig:
                k = k[k['G2'] >= 3.84]
            k = k.sort_values('G2', ascending=False)
            if k.empty:
                st.info('Характерных слов не найдено при выбранных условиях.')
            else:
                cols = {'lemma': 'Слово', 'pos_ru': 'Часть речи', 'n': 'Раз', 'per10k': 'На 10 000 слов',
                        'log_ratio': 'Во сколько раз чаще (log2)', 'G2': 'G2'}
                ranking(k.round({'per10k': 1, 'log_ratio': 2, 'G2': 1}), 'lemma', 'lemma', 'word', cols, 'G2',
                        'Насколько слово характерно для гонщика (G2)', 'w_ex', driver_id, mode, year)

# коллокации
with tabs[1]:
    if tier == 'insufficient':
        st.info('Для этого режима и периода коллокации не рассчитываются: слишком мало текста.')
    else:
        c = sel(cs, driver_id, mode, scope, year)
        if c.empty:
            st.info('Нет коллокаций для выбранного режима и периода.')
        else:
            c1, c2 = st.columns(2)
            nw = c1.radio('Длина', [2, 3], format_func=lambda n: 'Биграммы' if n == 2 else 'Триграммы',
                          horizontal=True, key='c_n')
            by = c2.radio('Сортировка', ['Самые частые', 'Характерные для гонщика'], horizontal=True, key='c_by')
            c = c[c['n_words'] == nw]
            if by == 'Самые частые':
                c = c.sort_values('count', ascending=False)
                cols = {'ngram': 'Фраза', 'count': 'Раз', 'per10k': 'На 10 000 слов', 'pmi': 'PMI', 'll': 'LL'}
                chart = ('per10k', 'Частота на 10 000 слов')
            else:
                c = c[(c['direction'] == 'over') & c['G2'].notna()].sort_values('G2', ascending=False)
                cols = {'ngram': 'Фраза', 'count': 'Раз', 'per10k': 'На 10 000 слов', 'pmi': 'PMI', 'll': 'LL', 'G2': 'G2'}
                chart = ('G2', 'Насколько фраза характерна для гонщика (G2)')
            if c.empty:
                st.info('Подходящих коллокаций не найдено.')
            else:
                st.caption('Слова приведены к начальной форме (лемме)')
                ranking(c.round({'per10k': 1, 'pmi': 1, 'll': 0, 'G2': 1}), 'ngram', 'ngram', 'colloc', cols,
                        chart[0], chart[1], 'c_ex', driver_id, mode, year)

# упоминания
with tabs[2]:
    m = sel(ms, driver_id, mode, scope, year)
    cats = [k for k in CATEGORIES if k in set(m['category'])]
    if m.empty or not cats:
        st.info('Нет упоминаний для выбранного режима и периода.')
    else:
        cat = st.radio('Категория', cats, format_func=CATEGORIES.get, horizontal=True, key='m_cat')
        m = m[m['category'] == cat].sort_values('count', ascending=False)
        m = m.assign(rel=m['relation_main'].map(RELATION_RU).fillna(''))
        cols = {'entity_name': 'Кто / что', 'rel': 'Отношение', 'count': 'Раз', 'per10k': 'На 10 000 слов',
                'share': 'Доля категории'}
        if cat not in ('driver', 'team'):
            cols.pop('rel')
        if cat == 'person_other':
            st.caption('Имена найдены автоматически (spaCy): среди них могут быть ошибки распознавания.')
        st.caption('Имя самого гонщика исключено: его обращения по имени смотрите на вкладке «Стиль речи».')
        ranking(m.round({'per10k': 1, 'share': 2}), 'entity_name', 'entity_id', 'mention', cols, 'count',
                'Число упоминаний', 'm_ex', driver_id, mode, year, n_chart=15)

# стиль речи
with tabs[3]:
    if tier == 'insufficient':
        st.info('Для этого режима и периода показатели стиля не рассчитываются: слишком мало текста.')
    else:
        mr = sel(morph, driver_id, mode, scope, year)
        ma = sel(morph, 'ALL', mode, scope, year)
        if mr.empty or ma.empty:
            st.info('Нет данных о стиле речи для выбранного режима и периода.')
        else:
            mr, ma = mr.iloc[0], ma.iloc[0]
            table = pd.DataFrame([(label, fmt.format(mr[c]) if pd.notna(mr[c]) else '—',
                                   fmt.format(ma[c]) if pd.notna(ma[c]) else '—')
                                  for c, label, fmt in MORPH_ROWS if c in mr.index],
                                 columns=['Показатель', row['full_name'], 'Все гонщики'])
            st.subheader('Показатели')
            show_table(table)

            st.subheader('Части речи')
            pos_cols = [c for c in morph.columns if c.startswith('pos_')]
            long = pd.DataFrame({'pos': [c[4:] for c in pos_cols],
                                 row['full_name']: [mr[c] for c in pos_cols],
                                 'Все гонщики': [ma[c] for c in pos_cols]})
            long = long.assign(pos=long['pos'].map(POS_RU).fillna(long['pos']))
            long = long[(long[row['full_name']] > 0.005) | (long['Все гонщики'] > 0.005)]
            fig = px.bar(long.melt('pos', var_name='Кто', value_name='Доля слов'), x='pos', y='Доля слов',
                         color='Кто', barmode='group')
            fig.update_xaxes(title=None)
            fig.update_yaxes(tickformat='.0%')
            show_plot(fig)

            st.subheader('Любимые стов-слова/филлеры')
            f = sel(fillers, driver_id, mode, scope, year)
            med = period_rows(fillers, mode, scope, year).groupby('filler')['per10k'].median().rename('Медиана по гонщикам')
            if f.empty:
                st.caption('Стоп-слов/филлеров не найдено.')
            else:
                f = f.sort_values('per10k', ascending=False).head(10).set_index('filler')['per10k']
                comp = pd.concat([f.rename(row['full_name']), med], axis=1, join='inner').reset_index()
                comp = comp.melt('filler', var_name='Кто', value_name='На 10 000 слов')
                fig = px.bar(comp, x='filler', y='На 10 000 слов', color='Кто', barmode='group')
                fig.update_xaxes(title=None)
                show_plot(fig)

            st.subheader('Обращения по имени')
            sm = sel(selfm, driver_id, mode, scope, year)
            sm_all = period_rows(selfm, mode, scope, year)
            if sm.empty:
                st.caption('Обращений по имени не найдено.')
            else:
                st.metric('Раз на 10 000 слов', f'{sm["per10k"].iloc[0]:.1f}',
                          delta=f'среднее по гонщикам {sm_all["per10k"].mean():.1f}', delta_color='off')
                st.caption('Сколько раз в выбранном режиме звучит имя самого гонщика: '
                           'чаще всего это инженер, который к нему обращается.')

# сравнение 
with tabs[4]:
    others = [i for i in ids if i != driver_id]
    other_id = st.selectbox('Сравнить с', others, format_func=labels.get, key='cmp')
    other = drivers[drivers['driver_id'] == other_id].iloc[0]
    t2, _ = tier_of(other, mode, year)
    st.caption(f'Режим «{mode_name}», период «{period}». Надёжность: '
               f'{row["full_name"]} — {TIER_TEXT.get(tier, tier)}; {other["full_name"]} — {TIER_TEXT.get(t2, t2)}')
    if 'insufficient' in (tier, t2):
        st.info('У одного из гонщиков слишком мало текста для сравнения в этом режиме и периоде.')
    else:
        cols2 = st.columns(2)
        for col, d_id, d_row in zip(cols2, [driver_id, other_id], [row, other]):
            k = sel(ws, d_id, mode, scope, year)
            k = k[(k['direction'] == 'over') & k['G2'].notna() & (k['G2'] >= 3.84)].sort_values('G2', ascending=False)
            col.subheader(d_row['full_name'])
            col.caption('Самые характерные слова')
            if k.empty:
                col.info('Нет характерных слов.')
            else:
                col.dataframe(k.head(15)[['lemma', 'n', 'per10k', 'G2']].round({'per10k': 1, 'G2': 1})
                              .rename(columns={'lemma': 'Слово', 'n': 'Раз', 'per10k': 'На 10 000'}),
                              hide_index=True, width='stretch')
        a, b = sel(morph, driver_id, mode, scope, year), sel(morph, other_id, mode, scope, year)
        if not a.empty and not b.empty:
            a, b = a.iloc[0], b.iloc[0]
            st.subheader('Стиль речи')
            show_table(pd.DataFrame([(label, fmt.format(a[c]) if pd.notna(a[c]) else '—',
                                      fmt.format(b[c]) if pd.notna(b[c]) else '—')
                                     for c, label, fmt in MORPH_ROWS if c in a.index],
                                    columns=['Показатель', row['full_name'], other['full_name']]))

# об анализе 
with tabs[5]:
    readme = DATA / 'README.md'
    if readme.exists():
        st.markdown(readme.read_text(encoding='utf-8'))
    st.caption(f'Гонщиков: {manifest["n_drivers"]}. Версия данных: {manifest["built"]}.')
