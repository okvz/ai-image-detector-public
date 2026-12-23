"""Pure evaluation rules for object/human followed by real/fake classification."""
import math

CLASSES = ('object_real', 'object_fake', 'human_real', 'human_fake')

def _probability(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Probability must be finite and between zero and one')
    return value

def classify(human_probability, branch_probability, branch_class_names,
             stage1_threshold=.5, branch_threshold=.5):
    human_probability = _probability(human_probability)
    branch_probability = _probability(branch_probability)
    stage1_threshold = _probability(stage1_threshold)
    branch_threshold = _probability(branch_threshold)
    if tuple(branch_class_names) not in (('real','fake'), ('fake','real')):
        raise ValueError('Branch class order must contain real and fake')
    domain = 'human' if human_probability >= stage1_threshold else 'object'
    authenticity = branch_class_names[int(branch_probability >= branch_threshold)]
    return domain, authenticity

def summarize(rows):
    if not rows:
        raise ValueError('No predictions to evaluate')
    matrix = [[0]*4 for _ in range(4)]
    groups = {c:dict(n=0,correct=0) for c in CLASSES}
    conditional = {d:dict(n=0,correct=0) for d in ('object','human')}
    routing = [[0,0],[0,0]]
    correct = stage1_correct = 0
    for row in rows:
        try:
            truth = row['true_domain']+'_'+row['true_auth']
            pred = row['pred_domain']+'_'+row['pred_auth']
            ti, pi = CLASSES.index(truth), CLASSES.index(pred)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError('Invalid four-class prediction row') from exc
        matrix[ti][pi] += 1
        good_route = row['true_domain'] == row['pred_domain']
        good = ti == pi
        correct += int(good)
        stage1_correct += int(good_route)
        routing[int(row['true_domain']=='human')][int(row['pred_domain']=='human')] += 1
        groups[truth]['n'] += 1
        groups[truth]['correct'] += int(good)
        if good_route:
            item = conditional[row['true_domain']]
            item['n'] += 1
            item['correct'] += int(row['true_auth']==row['pred_auth'])
    for item in [*groups.values(), *conditional.values()]:
        item['accuracy'] = item['correct']/item['n'] if item['n'] else None
    return dict(n=len(rows),correct=correct,accuracy=correct/len(rows),
                stage1_correct=stage1_correct,stage1_accuracy=stage1_correct/len(rows),
                class_order=list(CLASSES),confusion_matrix=matrix,
                stage1_confusion_matrix=routing,groups=groups,conditional_stage2=conditional)
