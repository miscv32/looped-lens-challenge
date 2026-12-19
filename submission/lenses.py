"""A token lens: a function the leaderboard calls on NDIF, once per layer visit it reads.

``submission.yaml`` names the function and the layer visits. The leaderboard runs the model
once per question. When those forward passes are over it wipes the prompts, and then calls the
function for each visit:

    lens(model: TransformersModel, h: torch.Tensor, block_states: torch.Tensor, layer: int) -> torch.Tensor

The model sets its state aside every six layers and starts the next block afresh, so a layer
visit is given two things. The lens gets both, at the question's read position only:

- ``h``: the running state of the current block as it enters the visit. A ``torch.Tensor`` of
  shape [hidden], which is [2304].
- ``block_states``: the states set aside by the blocks before it, oldest first. A
  ``torch.Tensor`` of shape [blocks, hidden]. The first is the read token's embedding. Visit 0
  has none and the last visits have four.

Both are ``torch.bfloat16``, carry no gradient, and are on the GPU of the layer they were read
at: the model is spread over several. ``layer`` is the visit's number, an ``int`` from 0 to 47.
``model`` is the model on NDIF, an ``nnsight.TransformersModel``: its modules can be called
(``model.lm_head(x)``), its weights cannot be read. The function is not given the prompt or any
other position.

The function returns token ids, best first: a ``torch.Tensor`` of integers, or a list of
``int``. The first ten are used.

Everything in this module executes on NDIF, so it can import only what NDIF has: the standard
library, torch, numpy, transformers and nnsight among others.
"""

import torch
from nnsight import TransformersModel


def logit_lens(model: TransformersModel, h: torch.Tensor, block_states: torch.Tensor, layer: int) -> torch.Tensor:
    """The model's own final norm and unembedding, applied early to the running state alone.
    No trained weights, and ``block_states`` is not used.

    The model itself first mixes the two, with ``model.model.language_model.final_input``. It
    also soft-caps its logits, which does not change their order, so that is left out.

    Args:
        model (nnsight.TransformersModel): The model on NDIF.
        h (torch.Tensor): The running state entering the layer visit, at the read position.
            Shape [2304], dtype torch.bfloat16.
        block_states (torch.Tensor): The states set aside by earlier blocks, at the same
            position. Shape [blocks, 2304] with 0 to 4 blocks, dtype torch.bfloat16.
        layer (int): The layer visit's number, 0 to 47.

    Returns:
        torch.Tensor: The ten likeliest token ids, best first. Shape [10], dtype torch.int64.
    """
    return _decode(model, h, h.dtype)


def _decode(model, h, dtype):
    scores = model.lm_head(model.model.language_model.norm(h).to(dtype))
    return scores.float().topk(10).indices


def fetch(repository: str, filename: str, token: str | None = None) -> dict:
    """A lens's published weights, downloaded by NDIF itself: a dict of tensors on the CPU.

    The starter lens has no weights and does not call this. A lens that does publishes them to
    the Hugging Face Hub as a safetensors file. Its function calls this the first time it runs
    and keeps the result in a variable of this module, which lasts for one NDIF request, so the
    weights are fetched once per request and never travel in it. The file is read straight into
    memory and nothing is left on NDIF's disk. NDIF has no Hugging Face token of its own, so a
    private repository needs yours passed as ``token``: read it from the environment at the top
    of this module (``os.environ.get("HF_TOKEN")``), which runs on your side of the request.
    """
    import urllib.request

    import safetensors.torch

    request = urllib.request.Request(f"https://huggingface.co/{repository}/resolve/main/{filename}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=600) as response:
        return safetensors.torch.load(response.read())


def coda_lens(model, h, block_states, layer):
    """Run Inkling's final block on the read token alone, without prompt history."""
    language = model.model.language_model
    h = h[None, None, :]
    blocks = block_states[None, None, :, :]
    for index in range(18, 24):
        decoder = language.layers[index]
        h = h.to(decoder.device)
        blocks = blocks.to(h.device)
        position = torch.zeros((1, 1), dtype=torch.long, device=h.device)
        next_h = decoder(h, blocks, position_ids=position, relative_distance=position)
        if index == 18:  # The first coda layer sets its input aside for later layers.
            blocks = torch.cat((blocks, h.unsqueeze(-2)), dim=-2)
        h = next_h

    mixed = language.final_input(blocks, h)[0]
    return _decode(model, mixed[0, 0], h.dtype)


_jpp = {}
_repository = "jadonm/inkling-jpp-benchmark-dev"


def jpp_lens(model, h, block_states, layer):
    """Apply the visit's affine map and keep distinct alphanumeric predictions."""
    if not _jpp:
        _jpp.update(fetch(_repository, "jpp.safetensors"))
    weight, bias = f"{layer}.weight", f"{layer}.bias"
    for key in (weight, bias):
        _jpp[key] = _jpp[key].to(h.device)
    x = torch.nn.functional.linear(h.float(), _jpp[weight], _jpp[bias])
    norm = model.model.language_model.norm
    x = x.to(device=norm.device, dtype=h.dtype).unsqueeze(0)
    logits = model.logit_softcap(model.lm_head(norm(x)).float()).flatten()
    _jpp["keep"] = _jpp["keep"].to(logits.device)
    ids = logits.masked_fill(~_jpp["keep"], -torch.inf).topk(30).indices.cpu()
    # Groups identify equal token text after stripping and lowercasing.
    seen = set()
    result = []
    for token, group in zip(ids.tolist(), _jpp["groups"][ids].tolist()):
        if group not in seen:
            seen.add(group)
            result.append(token)
            if len(result) == 10:
                break
    return result


# Inkling tokenizer metadata. IDs for decimal strings, special tokens and
# whitespace after decoding, respectively. See experiments/benchmark/check_franken.py.
_decimal = {
    15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 6637, 6638, 6639, 6640, 6641, 6642, 6643, 6644,
    6645, 6646, 25482, 25483, 25484, 25485, 25486, 25487, 25488, 25489, 25490, 25518, 25813,
    25814, 25815, 25816, 25817, 25818, 25819, 25820, 25821, 25841, 25940, 25941, 25942, 25943,
    25944, 25945, 25946, 25947, 25948, 25949, 26063, 26064, 26065, 26066, 26067, 26068, 26069,
    26070, 26071, 26088, 26089, 26090, 26091, 26092, 26093, 26094, 26095, 26096, 26097, 26114,
    26156, 26157, 26158, 26159, 26160, 26161, 26162, 26163, 26164, 26165, 26166, 26167, 26168,
    26169, 26170, 26171, 26172, 26173, 26174, 26189, 26399, 26400, 26401, 26402, 26403, 26404,
    26405, 26406, 26407, 26420, 26531, 26532, 26533, 26534, 26535, 26536, 26537, 26538, 26539,
    26551, 26916, 26917, 26918, 27167, 27168, 27169, 27868, 27879, 27880, 27881, 27882, 27883,
    27884, 27885, 27886, 27887, 27889, 68018, 68020, 68026, 68028, 68033, 68040, 68052, 68058,
    68063, 68073, 68079, 68080, 68084, 68105, 68107, 68111, 68120, 68128, 68139, 68154, 68160,
    68169, 68189, 68199, 68205, 68206, 68209, 68237, 68251, 68273, 68278, 68286, 68337, 68340,
    68341, 68346, 68358, 68366, 68383, 68388, 68402, 68410, 68426, 68429, 68435, 68436, 68472,
    68486, 68519, 68523, 68529, 68554, 68559, 68572, 68573, 68602, 68609, 68620, 68623, 68648,
    68651, 68661, 68672, 68706, 68741, 68742, 68800, 68828, 68845, 68852, 68872, 68907, 68916,
    68938, 68976, 69015, 69022, 69026, 69032, 69042, 69048, 69148, 69150, 69307, 69372, 69377,
    69387, 69395, 69436, 69463, 69464, 69503, 69520, 69526, 69535, 69580, 69588, 69598, 69663,
    69708, 69717, 69747, 69755, 69781, 69910, 69950, 69981, 69985, 70001, 70031, 70039, 70052,
    70063, 70070, 70072, 70091, 70178, 70280, 70293, 70339, 70362, 70415, 70498, 70506, 70518,
    70564, 70631, 70659, 70736, 70755, 70827, 70904, 70915, 70935, 70947, 70991, 71033, 71039,
    71060, 71184, 71191, 71295, 71303, 71399, 71501, 71532, 71584, 71619, 71715, 71766, 71786,
    71812, 71898, 71905, 72000, 72073, 72262, 72291, 72351, 72359, 72376, 72398, 72452, 72476,
    72500, 72552, 72563, 72591, 72611, 72696, 72759, 72823, 72887, 72891, 72892, 72916, 72926,
    72942, 72954, 73003, 73129, 73157, 73203, 73280, 73305, 73336, 73340, 73388, 73458, 73500,
    73588, 73599, 73613, 73630, 73648, 73685, 73712, 73757, 73810, 73820, 73867, 73886, 73891,
    73893, 73911, 73953, 74064, 74092, 74125, 74162, 74208, 74219, 74240, 74293, 74358, 74361,
    74377, 74397, 74423, 74468, 74475, 74503, 74537, 74636, 74656, 74695, 74702, 74796, 74856,
    74860, 74908, 74938, 74962, 75036, 75096, 75200, 75319, 75338, 75350, 75383, 75480, 75520,
    75678, 75758, 75796, 75905, 75908, 75922, 75932, 75957, 76079, 76096, 76237, 76487, 76498,
    76538, 76750, 76789, 76829, 76834, 76914, 77044, 77187, 77211, 77239, 77273, 77473, 77547,
    77553, 77586, 77640, 77681, 77718, 77767, 77793, 77863, 77878, 77943, 78014, 78179, 78239,
    78251, 78294, 78640, 78788, 78801, 78884, 78993, 79011, 79018, 79117, 79130, 79151, 79160,
    79180, 79185, 79212, 79281, 79342, 79365, 79482, 79583, 79613, 79690, 79693, 79720, 79817,
    79855, 80042, 80122, 80194, 80345, 80346, 80378, 80388, 80393, 80400, 80405, 80440, 80506,
    80507, 80515, 80535, 80536, 80616, 80730, 80814, 80867, 80940, 81069, 81159, 81170, 81219,
    81226, 81231, 81254, 81271, 81323, 81374, 81388, 81554, 81573, 81701, 81752, 81764, 81773,
    81842, 81999, 82049, 82075, 82091, 82136, 82139, 82228, 82229, 82272, 82305, 82313, 82323,
    82386, 82421, 82444, 82506, 82509, 82526, 82553, 82591, 82615, 82624, 82746, 82974, 83011,
    83020, 83072, 83079, 83100, 83140, 83185, 83198, 83319, 83334, 83412, 83529, 83546, 83657,
    83679, 83690, 83729, 83734, 83774, 83786, 83790, 83795, 83811, 83823, 83856, 83872, 83876,
    83878, 83936, 83940, 83979, 84039, 84105, 84131, 84168, 84189, 84204, 84296, 84342, 84349,
    84360, 84411, 84416, 84483, 84550, 84554, 84606, 84639, 84650, 84689, 84743, 84879, 84893,
    84943, 84990, 85138, 85147, 85265, 85305, 85347, 85362, 85387, 85415, 85453, 85465, 85667,
    85690, 85738, 85762, 85877, 85883, 85923, 85924, 86099, 86118, 86179, 86219, 86220, 86294,
    86374, 86437, 86444, 86761, 86910, 86994, 86997, 87007, 87016, 87069, 87123, 87374, 87401,
    87426, 87522, 87527, 87581, 87604, 87655, 87678, 87706, 87715, 87724, 87740, 87753, 87847,
    87867, 87885, 87934, 87968, 87994, 88031, 88042, 88068, 88077, 88150, 88167, 88250, 88312,
    88347, 88395, 88561, 88570, 88717, 88729, 88753, 88761, 88765, 88775, 88812, 88870, 88891,
    88954, 88974, 88996, 89065, 89068, 89098, 89230, 89249, 89275, 89315, 89430, 89431, 89439,
    89505, 89529, 89548, 89637, 89745, 89758, 89878, 89988, 90004, 90046, 90057, 90145, 90180,
    90197, 90211, 90213, 90232, 90272, 90301, 90318, 90333, 90353, 90356, 90460, 90464, 90538,
    90634, 90690, 90735, 90738, 90752, 90787, 90808, 91157, 91198, 91203, 91261, 91315, 91322,
    91335, 91342, 91354, 91417, 91430, 91485, 91492, 91505, 91560, 91609, 91715, 91816, 91884,
    91902, 91927, 91957, 92089, 92152, 92166, 92215, 92226, 92279, 92289, 92304, 92425, 92439,
    92560, 92616, 92724, 92814, 92870, 92871, 92897, 92914, 92931, 92945, 93018, 93062, 93068,
    93127, 93137, 93142, 93150, 93162, 93238, 93254, 93265, 93293, 93300, 93319, 93323, 93360,
    93397, 93448, 93477, 93478, 93521, 93554, 93565, 93569, 93570, 93583, 93679, 93719, 93746,
    93778, 93807, 93834, 93858, 93889, 93893, 93922, 93938, 93946, 93961, 93964, 93971, 93984,
    94039, 94063, 94076, 94141, 94142, 94172, 94191, 94208, 94234, 94289, 94295, 94316, 94361,
    94366, 94483, 94486, 94504, 94508, 94527, 94558, 94565, 94568, 94579, 94586, 94593, 94614,
    94654, 94663, 94683, 94746, 94862, 94868, 94888, 94981, 94994, 95009, 95051, 95062, 95138,
    95182, 95225, 95242, 95245, 95280, 95325, 95402, 95470, 95480, 95488, 95515, 95625, 95629,
    95699, 95788, 95843, 95893, 95942, 95947, 95967, 95968, 96026, 96099, 96112, 96126, 96205,
    96206, 96333, 96354, 96367, 96385, 96445, 96514, 96574, 96614, 96624, 96657, 96682, 96689,
    96693, 96726, 96756, 96759, 96775, 96823, 96840, 96847, 96860, 96870, 96964, 97019, 97022,
    97023, 97053, 97069, 97179, 97220, 97234, 97241, 97258, 97293, 97313, 97347, 97365, 97390,
    97400, 97430, 97542, 97757, 97768, 97947, 97948, 98001, 98023, 98026, 98129, 98169, 98188,
    98205, 98222, 98238, 98263, 98288, 98319, 98331, 98537, 98544, 98575, 98602, 98613, 98630,
    98632, 98644, 98653, 98658, 98660, 98693, 98718, 98797, 98870, 98871, 98912, 98942, 98955,
    98959, 98971, 99001, 99019, 99053, 99054, 99073, 99077, 99083, 99096, 99113, 99129, 99171,
    99207, 99213, 99313, 99326, 99354, 99363, 99364, 99417, 99457, 99486, 99498, 99501, 99526,
    99530, 99593, 99600, 99601, 99625, 99629, 99648, 99732, 99748, 99790, 99814, 99832, 99878,
    99880, 99902, 99928, 99955, 99996, 100003, 100008, 100011, 100035, 100057, 100081, 100089,
    100142, 100271, 100304, 100325, 100328, 100339, 100345, 100365, 100461, 100555, 100556,
    100559, 100626, 100665, 100671, 100720, 100721, 100731, 100760, 100798, 100908, 100909,
    100923, 100965, 100987, 101003, 101010, 101037, 101135, 101136, 101196, 101202, 101211,
    101238, 101296, 101327, 101361, 101388, 101422, 101426, 101435, 101447, 101453, 101457,
    101483, 101490, 101508, 101509, 101519, 101553, 101573, 101606, 101616, 101631, 101679,
    101686, 101704, 101706, 101727, 101728, 101735, 101750, 101778, 101779, 101800, 101824,
    101826, 101863, 101864, 101872, 101882, 101937, 101982, 102021, 102039, 102062, 102103,
    102114, 102120, 102121, 102138, 102140, 102157, 102190, 102194, 102225, 102252, 102292,
    102299, 102342, 102484, 102493, 102530, 102569, 102570, 102588, 102638, 102650, 102665,
    102691, 102710, 102740, 102814, 102871, 102886, 102926, 102935, 102936, 103000, 103026,
    103034, 103057, 103135, 103143, 103148, 103149, 103192, 103198, 103233, 103279, 103309,
    103321, 103334, 103341, 103342, 103343, 103374, 103379, 103390, 103396, 103459, 103475,
    103484, 103496, 103540, 103546, 103550, 103551, 103552, 103595, 103600, 103601, 103602,
    103625, 103644, 103668, 103679, 103757, 103769, 103784, 103826, 103835, 103840, 103858,
    103887, 103900, 103905, 103919, 103940, 103949, 103979, 103980, 103981, 104042, 104055,
    104066, 104206, 104236, 104244, 104259, 104260, 104297, 104298, 104311, 104326, 104327,
    104348, 104393, 104395, 104453, 104479, 104486, 104490, 104491, 104498, 104524, 104530,
    104531, 104551, 104577, 104608, 104658, 104675, 104697, 104736, 104755, 104819, 104836,
    104837, 104838, 104854, 104877, 104898, 104902, 104923, 104934, 104944, 105016, 105044,
    105144, 105145, 105152, 105198, 105253, 105278, 105297, 105311, 105326, 105404, 105429,
    105434, 105435, 105478, 105519, 105521, 105564, 105571, 105598, 105634, 105693, 105694,
    105719, 105754, 105787, 105799, 105844, 105866, 105876, 105888, 105902, 105930, 105942,
    105947, 105962, 106021, 106028, 106061, 106077, 106086, 106109, 106128, 106173, 106174,
    106221, 106237, 106249, 106250, 106268, 106297, 106315, 106355, 106356, 106369, 106469,
    106561, 106629, 106637, 106660, 106784, 106814, 106907, 106922, 106923, 106928, 107030,
    107047, 107058, 107118, 107159, 107210, 107246, 107290, 107414, 107705, 107835, 107870,
    108010, 108018, 108077, 108112, 108135, 108214, 108226, 108367, 108545, 108784, 108787,
    108957, 109458, 111408, 112972, 118069, 118245, 119077, 120487, 120620, 121210, 121801,
    121933, 122220, 122336, 122464, 123360, 123906, 124709, 125070, 125314, 126766, 126858,
    126965, 128335, 128838, 130939, 131677, 131917, 133816, 134379, 135444, 136158, 136591,
    137395, 141411, 141541, 142400, 142958, 143095, 143348, 144387
}
_excluded = {
    199998, 199999, 200000, 200001, 200002, 200003, 200004, 200005, 200006, 200007, 200008,
    200009, 200010, 200011, 200012, 200013, 200014, 200015, 200016, 200017, 200018, 200019,
    200020, 200021, 200022, 200023, 200024, 200025, 200026, 200027, 200028, 200029, 200030,
    200031, 200032, 200033, 200034, 200035, 200036, 200037, 200038, 200039, 200040, 200041,
    200042, 200043, 200044, 200045, 200046, 200047, 200048, 200049, 200050, 200051, 200052,
    200053, 200054, 200055, 200056, 200057
}
_blank = {
    197, 198, 199, 200, 201, 216, 217, 218, 219, 220, 1377, 1403, 1859, 29395, 29396, 68014,
    68017, 68019, 68038, 68247, 68550, 68710, 68911, 70392, 70541, 77512, 77804, 77928, 85717,
    87650, 90346, 91584, 91917, 111833, 117762, 118472, 120008, 125285, 126477, 130193, 133921,
    134427, 135032, 142647, 143835, 149859, 149860, 149861, 149862, 149863, 149864, 149865,
    149866, 149867, 149868, 149869, 149870, 149871, 149872, 149873, 149874, 149875, 150148,
    150213, 150835, 152441, 160988, 175680, 175963, 178180, 178503, 182136, 183866, 185216,
    186673, 188215, 190269, 191022, 191801, 197045
}


def _distinct(ids, groups):
    seen = set()
    result = []
    for token in ids:
        group = groups[token]
        if token not in _blank and group not in seen:
            seen.add(group)
            result.append(token)
            if len(result) == 10:
                break
    return result


def _rank(plain, candidates, raw, boosted, groups):
    from itertools import zip_longest

    # Preserve the numeric prefix from the original 30-candidate decoder.
    plain = _distinct(plain, groups)
    raw = _distinct(raw, groups)
    numbers = []
    if any(i in _decimal for i in raw):
        for pair in zip_longest(raw, _distinct(boosted, groups)):
            numbers.extend(i for i in pair if i in _decimal)
    elif plain and all(i in _decimal for i in plain):
        numbers = plain[:1]
    words = [i for i in candidates if i not in _decimal and i not in _excluded]
    return _distinct(numbers + words, groups)


def franken_lens(model, h, block_states, layer):
    """Franken coverage clean, with no language reranking."""
    if not _jpp:
        _jpp.update(fetch(_repository, "jpp.safetensors"))
    if "group_ids" not in _jpp:
        _jpp["group_ids"] = _jpp["groups"].tolist()
        numeric = torch.zeros_like(_jpp["keep"])
        numeric[list(_decimal)] = True
        _jpp["numeric"] = numeric

    weight, bias = f"{layer}.weight", f"{layer}.bias"
    for key in (weight, bias):
        _jpp[key] = _jpp[key].to(h.device)
    x = torch.nn.functional.linear(h.float(), _jpp[weight], _jpp[bias]).to(h.dtype)
    norm = model.model.language_model.norm
    inputs = torch.stack((x, h)) if layer == 44 else x.unsqueeze(0)
    scores = model.lm_head(norm(inputs.to(norm.device))).float()
    logits = model.logit_softcap(scores[0])
    _jpp["keep"] = _jpp["keep"].to(logits.device)
    logits = logits.masked_fill(~_jpp["keep"], -torch.inf)
    raw, boosted = [], []
    if layer == 44:
        numeric = _jpp["numeric"] = _jpp["numeric"].to(logits.device)
        mass = (logits.softmax(-1) * numeric).sum()
        boost = 5 * torch.sigmoid((mass - 0.02) / 0.005)
        raw = scores[1].topk(30).indices.tolist()
        boosted = (logits + boost * numeric).topk(30).indices.tolist()

    # With tied scores topk(30) and topk(1024) can order tokens differently.
    plain = logits.topk(30).indices.tolist()
    values, ids = logits.topk(1024)
    candidates = _concept_candidates(values, ids, block_states, layer).tolist()
    return _rank(plain, candidates, raw, boosted, _jpp["group_ids"])


PATCH_BUDGET = {"object": 4, "colour": 4, "attribute": 2}
_patch_cpu = {}
_patch_devices = {}


def _patch_features(state, center):
    x = torch.nn.functional.normalize(state.float(), dim=-1)
    return torch.nn.functional.normalize(x - center, dim=-1)


def _colour_features(x):
    # Piecewise linear on either side of each centered activation's zero.
    return torch.cat((x, x.abs()), dim=-1)


def _is_patch(block_states, weights):
    # task-v1's visual head. The second head only separates the two text
    # classes, which both go to Franken. Visual includes post-image text.
    x = _patch_features(block_states[..., -1, :], weights["visual.center"])
    visual = torch.nn.functional.linear(x, weights["visual.weight"], weights["visual.bias"])
    return (visual.argmax(-1) == 0) & (block_states[..., 0, :].float().norm(dim=-1) < 25)


def _patch_readout(h, block_states, layer, weights):
    # Each family selects its best available source on validation images.
    predictions = []
    for family, count in PATCH_BUDGET.items():
        prefix = f"zero.{family}." if "zero.object.source" in weights else f"{layer}.{family}."
        source = weights[prefix + "source"]
        state = h if source == -1 else block_states[..., source, :]
        x = _patch_features(state, weights[prefix + "center"])
        if family == "colour" and "colour.nonlinear" in weights:
            x = _colour_features(x)
        scores = torch.nn.functional.linear(x, weights[prefix + "weight"], weights[prefix + "bias"])
        ids = weights[family]
        predictions.append(ids[scores.topk(min(len(ids), count)).indices])
    # Scores from different heads are not calibrated against each other.
    return torch.stack([group[..., rank] for rank in range(max(PATCH_BUDGET.values()))
                        for group in predictions if rank < group.shape[-1]], dim=-1)


def routed_lens(model, h, block_states, layer):
    """Keep the original Franken path for text, including text following images."""
    if block_states[0].float().norm() < 25:
        if not _patch_cpu:
            _patch_cpu.update(fetch(_repository, "patch-v1.safetensors"))
        if h.device not in _patch_devices:
            _patch_devices[h.device] = {
                k: v.item() if k.endswith(".source") else v.to(h.device)
                for k, v in _patch_cpu.items()
            }
        weights = _patch_devices[h.device]
        if _is_patch(block_states, weights):
            return _patch_readout(h, block_states, layer, weights)
    return franken_lens(model, h, block_states, layer)


def classify(block_states, layer, weights):
    """For visits 43–47 return visual=0, numeric=1 or semantic=2, optionally batched."""
    if not 43 <= layer <= 47:
        raise ValueError("task-v1 requires visits 43–47")

    def scores(state, key):
        x = torch.nn.functional.normalize(state.float(), dim=-1)
        x = torch.nn.functional.normalize(x - weights[key + ".center"], dim=-1)
        return torch.nn.functional.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    visual = scores(block_states[..., -1, :], "visual").argmax(-1) == 0
    text = scores(block_states[..., -2, :], "text")[..., 1:].argmax(-1) + 1
    return text.masked_fill(visual, 0)


def support(group, mass):
    """Sum evidence for related candidates within a single layer visit."""
    keys, order = group.sort(-1)
    runs = torch.ones_like(keys)
    runs[..., 1:] = (keys[..., 1:] != keys[..., :-1]).long()
    index = (runs.cumsum(-1) - 1).scatter(-1, order, runs.cumsum(-1) - 1)
    return torch.zeros_like(mass).scatter_add_(-1, index, mass).gather(-1, index)


def concept_scores(values, ids, layer, weights):
    """Input is a single masked J++ top-1024, ordered by logit."""
    v = values.float()
    rank = torch.arange(1, v.numel() + 1, device=v.device).float().log()
    pieces = [v - v[0], rank, torch.full_like(v, layer - 43)]
    if "stem" in weights:
        mass = (-rank * .5).exp()
        for key in ("group", "stem", "prefix"):
            g = weights[key][ids]
            pieces.extend([support(g, mass) - mass, support(g, torch.ones_like(mass)).log()])
    if "rhyme" in weights:
        rhyme, g = weights["rhyme"][ids], weights["group"][ids]
        for w in (mass, torch.ones_like(mass)):
            pieces.append((support(rhyme, w) - support(g, w)).clamp_min(0).log1p())
        top = weights["lexical"][ids[:32]]
        for col in (1, 2, 3, 4, 5, 6, 12):
            pieces.append(top[:, col].mean().expand_as(v))
    x = torch.cat((torch.stack(pieces, -1), weights["lexical"][ids]), -1)
    if "background" in weights:
        x = torch.cat((x, weights["background"][layer - 43, ids, None]), -1)
    x = ((x - weights["mean"]) / weights["std"]).clamp(-6, 6)
    x = torch.nn.functional.linear(x, weights["0.weight"], weights["0.bias"])
    return torch.nn.functional.linear(torch.nn.functional.silu(x), weights["2.weight"], weights["2.bias"]).squeeze(-1)


_concept_cpu = {}
_concept_devices = {}


def _concept_candidates(values, ids, block_states, layer):
    if not _concept_cpu:
        _concept_cpu.update(fetch(_repository, "concept-contrast.safetensors"))
    device = values.device
    if device not in _concept_devices:
        _concept_devices[device] = {k: v.to(device) for k, v in _concept_cpu.items()}
    weights = _concept_devices[device]
    if classify(block_states.to(device), layer, weights).item() != 2:
        return ids
    scores = concept_scores(values, ids, layer, weights)
    return ids[scores.argsort(descending=True, stable=True)]
