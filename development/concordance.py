from pathlib import Path

import pandas as pd

empty_cols = ['year', 'grand_prix', 'speaker', 'prev', 'left', 'kw', 'right', 'next', 'total']


def _sentences(proc):
    return pd.read_parquet(Path(proc) / 'dataset_sentences_labeled.parquet',
                           columns=['sent_id', 'msg_id', 'sent_idx', 'text', 'grand_prix'])


def load_data(proc):
    ct = pd.read_parquet(Path(proc) / 'content_tokens.parquet')
    return ct, _sentences(proc)


def load_colloc_data(proc):
    occ = pd.read_parquet(Path(proc) / 'colloc_occ.parquet')
    return occ, _sentences(proc)


def _kwic(hits, s, total):
    '''hits: выбранные вхождения со столбцами sent_id, start, end, year, pred_seq.'''
    hits = hits.merge(s, on='sent_id', how='left')

    # соседние предложения внутри той же реплики
    by_pos = s.set_index(['msg_id', 'sent_idx'])['text']
    prev_t = [by_pos.get((m, i - 1), '') for m, i in zip(hits['msg_id'], hits['sent_idx'])]
    next_t = [by_pos.get((m, i + 1), '') for m, i in zip(hits['msg_id'], hits['sent_idx'])]

    return pd.DataFrame({
        'year': hits['year'].values,
        'grand_prix': hits['grand_prix'].values,
        'speaker': hits['pred_seq'].values,
        'prev': prev_t,
        'left': [t[:a] for t, a in zip(hits['text'], hits['start'])],
        'kw': [t[a:b] for t, a, b in zip(hits['text'], hits['start'], hits['end'])],
        'right': [t[b:] for t, b in zip(hits['text'], hits['end'])],
        'next': next_t,
        'total': total,
    })


def _select(df, mask_cols, speaker, year, n, seed):
    m = pd.Series(True, index=df.index)
    for col, val in mask_cols.items():
        m &= df[col] == val
    if speaker:
        m &= df['pred_seq'] == speaker
    if year is not None:
        m &= df['year'] == year
    hits = df[m]
    total = len(hits)
    return hits.sample(min(n, total), random_state=seed), total


def get_context(ct, s, driver_id, lemma, speaker=None, year=None, n=5, seed=0):
    '''Случайные n примеров слова (по лемме).

    speaker: 'D' (гонщик), 'E' (инженер) или None (весь канал); year: год или None.
    left + kw + right = предложение; kw (искомое слово) на сайте выделяется.
    total одинаков во всех строках: сколько всего вхождений нашлось.
    '''
    hits, total = _select(ct, {'driver_id': driver_id, 'lemma_norm': lemma}, speaker, year, n, seed)
    if total == 0:
        return pd.DataFrame(columns=empty_cols)
    hits = hits.assign(start=hits['idx'], end=hits['idx'] + hits['surface'].str.len())
    return _kwic(hits, s, total)


def get_colloc_context(occ, s, driver_id, ngram, speaker=None, year=None, n=3, seed=0):
    '''Случайные n примеров коллокации (по леммам, например 'front left').
    kw содержит всю фразу от первого до последнего слова.'''
    hits, total = _select(occ, {'driver_id': driver_id, 'ngram': ngram}, speaker, year, n, seed)
    if total == 0:
        return pd.DataFrame(columns=empty_cols)
    hits = hits.assign(start=hits['idx_start'], end=hits['idx_end'])
    return _kwic(hits, s, total)


def show(df):
    '''Печать в виде строк KWIC для проверки в тетради.'''
    for r in df.itertuples():
        print(f'[{r.year} {r.grand_prix} | {r.speaker}]')
        if r.prev:
            print('   …', r.prev)
        print('   ', f'{r.left}[[{r.kw}]]{r.right}')
        if r.next:
            print('   …', r.next)
    if len(df):
        print(f'\nвсего вхождений: {df["total"].iloc[0]}')


def load_mention_data(proc):
    occ = pd.read_parquet(Path(proc) / 'mentions_occ.parquet')
    return occ, _sentences(proc)


def get_mention_context(occ, s, driver_id, entity_id, speaker=None, year=None, n=3, seed=0):
    '''Случайные n упоминаний сущности (например, 'driver:VALBOT01', 'team:Ferrari', 'tyre:soft')
    в канале гонщика driver_id. kw содержит найденное слово или фразу.'''
    hits, total = _select(occ, {'driver_id': driver_id, 'entity_id': entity_id}, speaker, year, n, seed)
    if total == 0:
        return pd.DataFrame(columns=empty_cols)
    hits = hits.assign(start=hits['idx_start'], end=hits['idx_end'])
    return _kwic(hits, s, total)


def load_site_examples(site_dir):
    '''Читает примеры из папки site_data (то, что будет у приложения).'''
    site_dir = Path(site_dir)
    return (pd.read_parquet(site_dir / 'examples.parquet'),
            pd.read_parquet(site_dir / 'example_sentences.parquet'))


def get_site_examples(ex, ss, kind, driver_id, item, speaker=None, year=None, n=5, seed=0):
    '''Примеры из site_data. kind: 'word' | 'colloc' | 'mention'; item: лемма, фраза или entity_id.
    Если задан год и в этом году есть примеры, берутся они, иначе из других лет.'''
    m = (ex['kind'] == kind) & (ex['driver_id'] == driver_id) & (ex['item'] == item)
    if speaker:
        m &= ex['speaker'] == speaker
    sel = ex[m]
    if sel.empty:
        return pd.DataFrame(columns=empty_cols)
    total = int(sel.groupby('speaker')['total'].first().sum())
    hits = sel.merge(ss, on='sent_id', how='left')
    if year is not None and (hits['year'] == year).any():
        hits = hits[hits['year'] == year]
    hits = hits.sample(min(n, len(hits)), random_state=seed)
    return pd.DataFrame({
        'year': hits['year'].values, 'grand_prix': hits['grand_prix'].values, 'speaker': hits['speaker'].values,
        'prev': hits['prev'].values,
        'left': [t[:a] for t, a in zip(hits['text'], hits['start'])],
        'kw': [t[a:b] for t, a, b in zip(hits['text'], hits['start'], hits['end'])],
        'right': [t[b:] for t, b in zip(hits['text'], hits['end'])],
        'next': hits['next'].values, 'total': total,
    })
