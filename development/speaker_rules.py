import re
import numpy as np
import pandas as pd

#параметры
MARGIN = 1                      # на сколько баллов один говорящий должен обойти другого
DEFAULT_PARAMS = dict(
    stay=0.68,                  # P(тот же говорящий) в обычном случае  (оценено по данным)
    stay_after_q=0.48,          # P(тот же говорящий) после вопроса     (оценено по данным)
    stay_ack=0.25,              # P(тот же говорящий) для «Copy», «Understood»
    alpha=0.8,                  # вес признаков против переходов
    echo_bonus=3,               # бонус D за короткий вопрос-эхо
    short_excl_bonus=1,         # бонус D за короткое восклицание
)

# правила по тексту (название, шаблон, вес для E, вес для D)
_RULES = [
# инженер
    ("box",         r"\bbox\b",                                                         2, 0),
    ("imperative",  r"^(push|stay out|stay|stay out|save|lift|keep|bring|use|switch|confirm|check|"
                    r"let|try|watch|defend|look|remember|don't|do not|no need|mode|"
                    r"target|go)\b",                                                    2, 0),
    ("you_strong",  r"\b(you're|you are|you've|you have|your|you will|you'll)\b",       2, 0),
    ("you_weak",    r"\byou\b",                                                         2, 0),
    ("request",     r"\b(can you|could you|would you|please)\b",                        2, 0),
    ("we",          r"\b(we're|we are|we've|we have|we'll|let's|our)\b",                    3, 0),
    ("race_info",   r"\b(tenths?|P1|P2|P3|P4|P5|P6|P7|P8|P9|P10|P11|P12|P13|P14|point|points|gap|delta|sector|DRS|undercut|overcut|purple|green|red|P\d+|"
                    r"lap \d+|\d+\.\d+)\b",                                             2, 0),
    ("praise",      r"\b(good job|well done|great job|nice one|good lap)\b",           2, 0),
    ("race_ctrl",   r"\b(penalty|investigation|noted|warning|stewards|black and white|"
                    r"yellow flag|red flag|safety car|VSC|virtual safety|track limits|"
                    r"head down|heads down)\b",                                     2, 0),
    # гонщик
    ("I",           r"\b(I|I'm|I've|I'll|I'd|my|me|feel)\b",                                 0, 3),
    ("driver_q",    r"\b(can|should|could|do|am|is|are|what|why|how|where) I\b",        0, 3),
    ("yeah_start",  r"^(yeah|yep|yes|well|um|uh|mm)\b",                                  0, 2),
    ("car_issue",   r"\b(no grip|graining|blistering|understeer|oversteer|locking|"
                    r"vibration|traffic|dirty air|slow|nothing|weird|strange|struggling|"
                    r"can't|cannot)\b",                                                  0, 1),
    ("exclaim",     r"\b(damn|crap|a joke|bloody|oh my god|come on|what the|what a|what was that|"
                    r"unbelievable|ridiculous|idiot|guys|folks|too much information|everyone)\b",                                0, 3),
]
RULES = [(n, re.compile(p, re.I), we, wd) for n, p, we, wd in _RULES]

#нейтральные
NEUTRAL = {'okay', 'ok', 'yeah', 'yes', 'no', 'alright', 'right', 'copy', 'copy that',
           'understood', 'thanks', 'thank you', 'cheers', 'mm', 'mm-hmm', 'got it',
           'sure', 'perfect', 'good', 'roger', 'fine'}

#список «фамилия + отрыв»
_NUM = (r'(?i:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|'
        r'fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|'
        r'sixty|seventy|eighty|ninety|hundred|oh|\d+)')
_DEC = rf'(?:{_NUM}(?:[ -]{_NUM})*\s+(?i:point)\s+{_NUM}(?:\s+{_NUM})*|\d+\.\d+)'
_ENTRY = re.compile(rf'\b[A-Z][a-z]+\b,?\s+{_DEC}\b')


def gap_list_count(text):
    return len(_ENTRY.findall(text))


#обращение по имени
class NameMatcher:
    def __init__(self, names_by_driver):
        self.names = names_by_driver
        self._cache = {}

    def get(self, driver_id):
        if driver_id not in self._cache:
            names = [n for n in self.names.get(driver_id, []) if n]
            self._cache[driver_id] = (
                re.compile(r'\b(' + '|'.join(map(re.escape, names)) + r')\b') if names else None)
        return self._cache[driver_id]


#разметка одного предложения Возвращает (метка, балл_E, балл_D, список_сработавших_правил)
def classify(text, driver_id, matcher):
    t = re.sub(r"[^\w' ]", '', text.lower()).strip()
    if t in NEUTRAL:
        return 'N', 0, 0, 'neutral'

    k = gap_list_count(text)
    if k >= 2:
        return 'E', 10, 0, f'gap_list({k})'

    e = d = 0
    hits = []
    if k == 1:
        e += 2
        hits.append('gap_entry')

    nr = matcher.get(driver_id)
    if nr and nr.search(text):
        e += 3
        hits.append('vocative')

    for name, rx, we, wd in RULES:
        if rx.search(text):
            e += we
            d += wd
            hits.append(name)

    if e - d >= MARGIN:
        label = 'E'
    elif d - e >= MARGIN:
        label = 'D'
    else:
        label = '?'
    return label, e, d, ','.join(hits)


# признаки, зависящие от соседей
_STOP = {'the', 'and', 'you', 'your', 'for', 'that', 'this', 'with', 'have', 'has', 'had',
         'are', 'was', 'not', 'but', 'its', 'our', 'can', 'will', 'now', 'just',
         'okay', 'yeah', 'copy'}


def _content_words(t):
    return {w for w in re.findall(r"[a-z']+", t.lower()) if w not in _STOP and len(w) > 2}


def add_context_features(s):
    prev_text = s.groupby('msg_id')['text'].shift(1).fillna('')
    s['is_q'] = s['text'].str.strip().str.endswith('?')
    s['echo'] = [t.strip().endswith('?') and len(t.split()) <= 3
                 and bool(_content_words(t) & _content_words(p))
                 for t, p in zip(s['text'], prev_text)]
    s['short_excl'] = s['text'].str.strip().str.endswith('!') & (s['n_words'] <= 4)
    return s


# Сглаживание по порядку
def viterbi(se, sd, is_q, is_ack, stay, stay_after_q, stay_ack, alpha):
    n = len(se)
    em = alpha * np.column_stack([se, sd]).astype(float)
    dp = np.zeros((n, 2))
    bp = np.zeros((n, 2), dtype=int)
    dp[0] = em[0]
    for t in range(1, n):
        if is_ack[t]:
            ps = stay_ack
        elif is_q[t - 1]:
            ps = stay_after_q
        else:
            ps = stay
        trans = np.log([[ps, 1 - ps], [1 - ps, ps]])
        for j in (0, 1):
            cand = dp[t - 1] + trans[:, j]
            bp[t, j] = cand.argmax()
            dp[t, j] = cand.max() + em[t, j]
    path = [int(dp[-1].argmax())]
    for t in range(n - 1, 0, -1):
        path.append(bp[t, path[-1]])
    return ['E' if s == 0 else 'D' for s in path[::-1]]

def label_report(s, by_driver=False):
    pct = lambda x: (x.value_counts(normalize=True) * 100).round(1).astype(str) + '%'

    print(f'Предложений: {len(s)}')
    print('\nИтоговые ярлыки (pred_seq):')
    print(pct(s['pred_seq']).to_string())
    print('\nОткуда ярлык (source):')
    print(pct(s['source']).to_string())
    print('\nДо сглаживания (pred; ? = нет признаков, N = нейтральное):')
    print(pct(s['pred']).to_string())

    print('\nИтог × источник, % от всех предложений:')
    ct = pd.crosstab(s['pred_seq'], s['source'], normalize='all') * 100
    print(ct.round(1).to_string())

    if by_driver:
        print('\nПо гонщикам, % предложений D (по убыванию числа предложений):')
        g = s.groupby('driver_id').agg(sentences=('pred_seq', 'size'),
                                       D=('pred_seq', lambda x: (x == 'D').mean() * 100))
        print(g.sort_values('sentences', ascending=False).round(1).to_string())
#главная функция
def label_sentences(sents, names_by_driver, params=None, verbose=False):
    p = {**DEFAULT_PARAMS, **(params or {})}
    s = sents.copy()
    assert (s.groupby('msg_id')['sent_idx'].diff().dropna() > 0).all(), \
            'предложения внутри реплики идут не по порядку'

    matcher = NameMatcher(names_by_driver)
    res = [classify(t, d, matcher) for t, d in zip(s['text'], s['driver_id'])]
    s[['pred', 'score_e', 'score_d', 'why']] = pd.DataFrame(res, index=s.index)

    s = add_context_features(s)
    s['se'] = s['score_e']
    s['sd'] = s['score_d'] + p['echo_bonus'] * s['echo'] + p['short_excl_bonus'] * s['short_excl']

    se, sd = s['se'].to_numpy(), s['sd'].to_numpy()
    is_q = s['is_q'].to_numpy()
    is_ack = (s['pred'] == 'N').to_numpy()

    out = np.empty(len(s), dtype=object)
    for _, pos in s.groupby('msg_id', sort=False).indices.items():
        out[pos] = viterbi(se[pos], sd[pos], is_q[pos], is_ack[pos],
                           p['stay'], p['stay_after_q'], p['stay_ack'], p['alpha'])
    s['pred_seq'] = out

    diff = s['se'] - s['sd']
    s['source'] = np.select([diff != 0, (s['se'] > 0) & (diff == 0)], ['rule', 'tie'],
                            default='context')
    if verbose:
        label_report(s)
    return s


#оценка переходов по данным
def estimate_transitions(s, min_gap=3):
    diff = s['se'] - s['sd']
    lab = pd.Series(np.where(diff > 0, 'E', 'D'), index=s.index).where(diff.abs() >= min_gap)
    prev = lab.groupby(s['msg_id']).shift(1)
    prev_q = s.groupby('msg_id')['is_q'].shift(1, fill_value=False).astype(bool)
    pair = lab.notna() & prev.notna()
    same = lab == prev
    return dict(stay=round(float(same[pair & ~prev_q].mean()), 2),
                stay_after_q=round(float(same[pair & prev_q].mean()), 2),
                n_pairs=int(pair.sum()))
