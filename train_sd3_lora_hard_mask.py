"""
LoRA fine-tuning of Stable Diffusion 3 Medium with LEARNABLE HARD MASKS on gate channels.

Adapts the DiT hard-mask approach to SD3's MMDiT architecture:
  - SD3 uses JointTransformerBlock with AdaLayerNormZero (for image + text streams).
  - Each AdaLayerNormZero has a Linear(embedding_dim, 6*embedding_dim) that produces
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp — exactly like DiT.
  - We inject LoRA into those Linear layers and learn hard 0/1 masks for the gate channels.
  - Training uses Flow Matching (Rectified Flow) loss, not DDPM.
  - Text conditioning is provided via pre-computed CLIP-L + CLIP-G + T5 embeddings
    derived from ImageNet class names (so we can reuse your existing data).

Key differences vs. train_lora_hard_mask.py (DiT):
  1. Model: SD3Transformer2DModel instead of DiT
  2. Gate sources: block.norm1.linear (image stream) + block.norm1_context.linear (text stream)
  3. Flow matching loss: L = ||v_pred - (noise - x0)||^2, v_pred = model(z_t, t, text_emb)
  4. No class embedding — uses text embeddings from SD3 text encoders
  5. Text embeddings pre-computed once for all 1000 ImageNet classes to save time

Usage:
    torchrun --nnodes=1 --nproc_per_node=4 train_sd3_lora_hard_mask.py \\
        --data-path /scratch/fs201038/wt93384/projects/compression_compensation/data/val \\
        --sd3-path /scratch/fs201038/wt93384/models/sd3-medium \\
        --lambda-sparse 0.3 \\
        --lora-rank 8 \\
        --lr 5e-4 \\
        --mask-lr 1e-2
"""

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torchvision.utils import save_image
import numpy as np
from collections import OrderedDict
from PIL import Image
from copy import deepcopy
from glob import glob
from time import time
import argparse
import logging
import math
import os

from diffusers import StableDiffusion3Pipeline, SD3Transformer2DModel
from diffusers.models.normalization import AdaLayerNormZero, AdaLayerNormZeroSingle


# fmt: off
# Complete ImageNet synset ID → human-readable English class name mapping
IMAGENET_SYNSET_TO_NAME = {
    "n01440764": "tench", "n01443537": "goldfish", "n01484850": "great white shark",
    "n01491361": "tiger shark", "n01494475": "hammerhead shark", "n01496331": "electric ray",
    "n01498041": "stingray", "n01514668": "cock", "n01514859": "hen", "n01518878": "ostrich",
    "n01530575": "brambling", "n01531178": "goldfinch", "n01532829": "house finch",
    "n01534433": "junco", "n01537544": "indigo bunting", "n01558993": "robin",
    "n01560419": "bulbul", "n01580077": "jay", "n01582220": "magpie", "n01592084": "chickadee",
    "n01601694": "water ouzel", "n01608432": "kite", "n01614925": "bald eagle",
    "n01616318": "vulture", "n01622779": "great grey owl", "n01629819": "European fire salamander",
    "n01630670": "common newt", "n01631663": "eft", "n01632458": "spotted salamander",
    "n01632777": "axolotl", "n01641577": "bullfrog", "n01644373": "tree frog",
    "n01644900": "tailed frog", "n01664065": "loggerhead", "n01665541": "leatherback turtle",
    "n01667114": "mud turtle", "n01667778": "terrapin", "n01669191": "box turtle",
    "n01675722": "banded gecko", "n01677366": "common iguana", "n01682714": "American chameleon",
    "n01685808": "whiptail", "n01687978": "agama", "n01689811": "frilled lizard",
    "n01692333": "alligator lizard", "n01693334": "Gila monster", "n01694178": "green lizard",
    "n01695060": "African chameleon", "n01697457": "Komodo dragon", "n01698640": "African crocodile",
    "n01704323": "Indian cobra", "n01728572": "thunder snake", "n01728920": "ringneck snake",
    "n01729322": "hognose snake", "n01729977": "green snake", "n01734418": "king snake",
    "n01735189": "garter snake", "n01737021": "water snake", "n01739381": "vine snake",
    "n01740131": "night snake", "n01742172": "boa constrictor", "n01744401": "rock python",
    "n01748264": "Indian cobra", "n01749939": "green mamba", "n01751748": "sea snake",
    "n01753488": "horned viper", "n01755581": "diamondback rattlesnake", "n01756291": "sidewinder",
    "n01768244": "trilobite", "n01770081": "harvestman", "n01770393": "scorpion",
    "n01773157": "black and gold garden spider", "n01773549": "barn spider",
    "n01773797": "garden spider", "n01774384": "black widow", "n01774750": "tarantula",
    "n01775062": "wolf spider", "n01776313": "tick", "n01784675": "centipede",
    "n01795545": "black grouse", "n01796340": "ptarmigan", "n01797886": "ruffed grouse",
    "n01798484": "prairie chicken", "n01806143": "peacock", "n01806567": "quail",
    "n01807496": "partridge", "n01817953": "African grey", "n01818515": "macaw",
    "n01819313": "sulphur-crested cockatoo", "n01820546": "lorikeet", "n01824575": "coucal",
    "n01828970": "bee eater", "n01829413": "hornbill", "n01833805": "hummingbird",
    "n01843065": "jacamar", "n01843383": "toucan", "n01847000": "drake",
    "n01855032": "red-breasted merganser", "n01855672": "goose", "n01860187": "black swan",
    "n01871265": "tusker", "n01872401": "echidna", "n01873310": "platypus",
    "n01877812": "wallaby", "n01882714": "koala", "n01883070": "wombat",
    "n01910747": "jellyfish", "n01914609": "sea anemone", "n01917289": "brain coral",
    "n01924916": "flatworm", "n01930112": "nematode", "n01943899": "conch",
    "n01944390": "snail", "n01945685": "slug", "n01950731": "sea slug",
    "n01955084": "chiton", "n01968897": "chambered nautilus", "n01978287": "Dungeness crab",
    "n01978455": "rock crab", "n01980166": "fiddler crab", "n01981276": "king crab",
    "n01983481": "American lobster", "n01984695": "spiny lobster", "n01985128": "crayfish",
    "n01986214": "hermit crab", "n01990800": "isopod", "n02002556": "white stork",
    "n02002724": "black stork", "n02006656": "spoonbill", "n02007558": "flamingo",
    "n02009229": "little blue heron", "n02009912": "American egret", "n02011460": "bittern",
    "n02012849": "crane", "n02013706": "limpkin", "n02017213": "European gallinule",
    "n02018207": "American coot", "n02018795": "bustard", "n02025239": "ruddy turnstone",
    "n02027492": "red-backed sandpiper", "n02028035": "redshank", "n02033041": "dowitcher",
    "n02037110": "oystercatcher", "n02051845": "pelican", "n02056570": "king penguin",
    "n02058221": "albatross", "n02066245": "grey whale", "n02071294": "killer whale",
    "n02074367": "dugong", "n02077923": "sea lion", "n02085620": "Chihuahua",
    "n02085782": "Japanese spaniel", "n02085936": "Maltese dog", "n02086079": "Pekinese",
    "n02086240": "Shih-Tzu", "n02086646": "Blenheim spaniel", "n02086910": "papillon",
    "n02087046": "toy terrier", "n02087394": "Rhodesian ridgeback", "n02088094": "Afghan hound",
    "n02088238": "basset", "n02088364": "beagle", "n02088466": "bloodhound",
    "n02088632": "bluetick", "n02089078": "black-and-tan coonhound", "n02089867": "Walker hound",
    "n02089973": "English foxhound", "n02090379": "redbone", "n02090622": "borzoi",
    "n02090721": "Irish wolfhound", "n02091032": "Italian greyhound", "n02091134": "whippet",
    "n02091244": "Ibizan hound", "n02091467": "Norwegian elkhound", "n02091635": "otterhound",
    "n02091831": "Saluki", "n02092002": "Scottish deerhound", "n02092339": "Weimaraner",
    "n02093256": "Staffordshire bullterrier", "n02093428": "American Staffordshire terrier",
    "n02093647": "Bedlington terrier", "n02093754": "Border terrier", "n02093859": "Kerry blue terrier",
    "n02093991": "Irish terrier", "n02094114": "Norfolk terrier", "n02094258": "Norwich terrier",
    "n02094433": "Yorkshire terrier", "n02095314": "wire-haired fox terrier",
    "n02095570": "Lakeland terrier", "n02095889": "Sealyham terrier", "n02096051": "Airedale",
    "n02096177": "cairn", "n02096294": "Australian terrier", "n02096437": "Dandie Dinmont",
    "n02096585": "Boston bull", "n02097047": "miniature schnauzer", "n02097130": "giant schnauzer",
    "n02097209": "standard schnauzer", "n02097298": "Scotch terrier", "n02097474": "Tibetan terrier",
    "n02097658": "silky terrier", "n02098105": "soft-coated wheaten terrier",
    "n02098286": "West Highland white terrier", "n02098413": "Lhasa", "n02099267": "flat-coated retriever",
    "n02099429": "curly-coated retriever", "n02099601": "golden retriever",
    "n02099712": "Labrador retriever", "n02099849": "Chesapeake Bay retriever",
    "n02100236": "German short-haired pointer", "n02100583": "vizsla", "n02100735": "English setter",
    "n02100877": "Irish setter", "n02101006": "Gordon setter", "n02101388": "Brittany spaniel",
    "n02101556": "clumber", "n02102040": "English springer", "n02102177": "Welsh springer spaniel",
    "n02102318": "cocker spaniel", "n02102480": "Sussex spaniel", "n02102973": "Irish water spaniel",
    "n02104029": "kuvasz", "n02104365": "schipperke", "n02105056": "groenendael",
    "n02105162": "malinois", "n02105251": "briard", "n02105412": "kelpie",
    "n02105505": "komondor", "n02105641": "Old English sheepdog", "n02105855": "Shetland sheepdog",
    "n02106030": "collie", "n02106166": "Border collie", "n02106382": "Bouvier des Flandres",
    "n02106550": "Rottweiler", "n02106662": "German shepherd", "n02107142": "Doberman",
    "n02107312": "miniature pinscher", "n02107574": "Greater Swiss Mountain dog",
    "n02107683": "Bernese mountain dog", "n02107908": "Appenzeller",
    "n02108000": "EntleBucher", "n02108089": "boxer", "n02108422": "bull mastiff",
    "n02108551": "Tibetan mastiff", "n02108915": "French bulldog", "n02109047": "Great Dane",
    "n02109525": "Saint Bernard", "n02109961": "Eskimo dog", "n02110063": "malamute",
    "n02110185": "Siberian husky", "n02110341": "dalmatian", "n02110627": "affenpinscher",
    "n02110806": "basenji", "n02110958": "pug", "n02111129": "Leonberg",
    "n02111277": "Newfoundland", "n02111500": "Great Pyrenees", "n02111889": "Samoyed",
    "n02112018": "Pomeranian", "n02112137": "chow", "n02112350": "keeshond",
    "n02112706": "Brabancon griffon", "n02113023": "Pembroke", "n02113186": "Cardigan",
    "n02113624": "toy poodle", "n02113712": "miniature poodle", "n02113799": "standard poodle",
    "n02113978": "Mexican hairless", "n02114367": "timber wolf", "n02114548": "white wolf",
    "n02114712": "red wolf", "n02114855": "coyote", "n02115641": "dingo",
    "n02115913": "dhole", "n02116738": "African hunting dog", "n02117135": "hyena",
    "n02119022": "red fox", "n02119789": "kit fox", "n02120079": "Arctic fox",
    "n02120505": "grey fox", "n02123045": "tabby", "n02123159": "tiger cat",
    "n02123394": "Persian cat", "n02123597": "Siamese cat", "n02124075": "Egyptian cat",
    "n02125311": "cougar", "n02127052": "lynx", "n02128385": "leopard",
    "n02128757": "snow leopard", "n02128925": "jaguar", "n02129165": "lion",
    "n02129604": "tiger", "n02130308": "cheetah", "n02132136": "brown bear",
    "n02133161": "American black bear", "n02134084": "ice bear", "n02134418": "sloth bear",
    "n02137549": "mongoose", "n02138441": "meerkat", "n02165105": "tiger beetle",
    "n02165456": "ladybug", "n02167151": "ground beetle", "n02168699": "long-horned beetle",
    "n02169497": "leaf beetle", "n02172182": "dung beetle", "n02174001": "rhinoceros beetle",
    "n02177972": "weevil", "n02190166": "fly", "n02206856": "bee", "n02219486": "ant",
    "n02226429": "grasshopper", "n02229544": "cricket", "n02231487": "walking stick",
    "n02233338": "cockroach", "n02236044": "mantis", "n02256656": "cicada",
    "n02259212": "leafhopper", "n02264363": "lacewing", "n02268443": "dragonfly",
    "n02268853": "damselfly", "n02276258": "admiral", "n02277742": "ringlet",
    "n02279972": "monarch", "n02280649": "cabbage butterfly", "n02281406": "sulphur butterfly",
    "n02281787": "lycaenid", "n02317335": "starfish", "n02319095": "sea urchin",
    "n02321529": "sea cucumber", "n02325366": "wood rabbit", "n02326432": "hare",
    "n02328150": "Angora", "n02342885": "hamster", "n02346627": "porcupine",
    "n02356798": "fox squirrel", "n02361337": "marmot", "n02363005": "beaver",
    "n02364673": "guinea pig", "n02389026": "sorrel", "n02391049": "zebra",
    "n02395406": "hog", "n02396427": "wild boar", "n02397096": "warthog",
    "n02398521": "hippopotamus", "n02403003": "ox", "n02408429": "water buffalo",
    "n02410509": "bison", "n02412080": "ram", "n02415577": "bighorn",
    "n02417914": "ibex", "n02422106": "hartebeest", "n02422699": "impala",
    "n02423022": "gazelle", "n02437312": "Arabian camel", "n02437616": "llama",
    "n02441942": "weasel", "n02442845": "mink", "n02443114": "polecat",
    "n02443484": "black-footed ferret", "n02444819": "otter", "n02445715": "skunk",
    "n02447366": "badger", "n02454379": "armadillo", "n02457408": "three-toed sloth",
    "n02480495": "orangutan", "n02480855": "gorilla", "n02481823": "chimpanzee",
    "n02483362": "gibbon", "n02483708": "siamang", "n02484975": "guenon",
    "n02486261": "patas", "n02486410": "baboon", "n02487347": "macaque",
    "n02488291": "langur", "n02488702": "colobus", "n02489166": "proboscis monkey",
    "n02490219": "marmoset", "n02492035": "capuchin", "n02492660": "howler monkey",
    "n02493509": "titi", "n02493793": "spider monkey", "n02494079": "squirrel monkey",
    "n02497673": "Madagascar cat", "n02500267": "indri", "n02504013": "Indian elephant",
    "n02504458": "African elephant", "n02509815": "lesser panda", "n02510455": "giant panda",
    "n02514041": "barracouta", "n02526121": "eel", "n02536864": "coho",
    "n02606052": "rock beauty", "n02607072": "anemone fish", "n02640242": "sturgeon",
    "n02641379": "gar", "n02643566": "lionfish", "n02655020": "puffer",
    "n02666196": "abacus", "n02667093": "abaya", "n02669723": "academic gown",
    "n02672831": "accordion", "n02676566": "acoustic guitar", "n02687172": "aircraft carrier",
    "n02690373": "airliner", "n02692877": "airship", "n02699494": "altar",
    "n02701002": "ambulance", "n02704792": "amphibian", "n02708093": "analog clock",
    "n02727426": "apiary", "n02730930": "apron", "n02747177": "ashcan",
    "n02749479": "assault rifle", "n02769748": "backpack", "n02776631": "bakery",
    "n02777292": "balance beam", "n02782093": "balloon", "n02783161": "ballpoint",
    "n02786058": "Band Aid", "n02787622": "banjo", "n02788148": "bannister",
    "n02790996": "barbell", "n02791270": "barber chair", "n02791851": "barbershop",
    "n02799071": "barn", "n02802426": "barometer", "n02804414": "barrel",
    "n02804610": "barrow", "n02807133": "baseball", "n02808304": "basketball",
    "n02808440": "bassinet", "n02814533": "beach wagon", "n02814860": "beacon",
    "n02815834": "beaker", "n02817516": "bearskin", "n02823428": "beer bottle",
    "n02823750": "beer glass", "n02825657": "bell cote", "n02834397": "bib",
    "n02835271": "bicycle-built-for-two", "n02837789": "bikini", "n02840245": "binder",
    "n02841315": "binoculars", "n02843684": "birdhouse", "n02859443": "boathouse",
    "n02860847": "bobsled", "n02865351": "bolo tie", "n02869837": "bonnet",
    "n02870880": "bookcase", "n02871525": "bookshop", "n02877765": "bottlecap",
    "n02879718": "bow", "n02883205": "bow tie", "n02892201": "brass",
    "n02892767": "brassiere", "n02894605": "breakwater", "n02895154": "breastplate",
    "n02906734": "broom", "n02909870": "bucket", "n02910353": "buckle",
    "n02916936": "bulletproof vest", "n02917067": "bullet train", "n02927161": "butcher shop",
    "n02930766": "cab", "n02939185": "caldron", "n02948072": "candle",
    "n02950826": "cannon", "n02951358": "canoe", "n02951585": "can opener",
    "n02963159": "cardigan", "n02965783": "car mirror", "n02966193": "carousel",
    "n02966687": "carpenter kit", "n02971356": "carton", "n02974003": "car wheel",
    "n02977058": "cash machine", "n02978881": "cassette", "n02979186": "cassette player",
    "n02980441": "castle", "n02981792": "catamaran", "n02988304": "CD player",
    "n02992211": "cello", "n02992529": "cellular telephone", "n02999410": "chain",
    "n03000684": "chainsaw", "n03014705": "chest", "n03016953": "chiffonier",
    "n03017168": "chime", "n03018349": "china cabinet", "n03026506": "Christmas stocking",
    "n03028079": "church", "n03032252": "cinema", "n03041632": "cleaver",
    "n03042490": "cliff dwelling", "n03045698": "cloak", "n03047690": "clog",
    "n03062245": "cocktail shaker", "n03063599": "coffee mug", "n03063689": "coffeepot",
    "n03065424": "coil", "n03075370": "combination lock", "n03085013": "computer keyboard",
    "n03089624": "confectionery", "n03095699": "container ship", "n03100240": "convertible",
    "n03109150": "corkscrew", "n03110669": "cornet", "n03124043": "cowboy boot",
    "n03124170": "cowboy hat", "n03125729": "cradle", "n03126707": "crane",
    "n03127747": "crash helmet", "n03127925": "crate", "n03131574": "crib",
    "n03133878": "Crock Pot", "n03134739": "croquet ball", "n03141823": "crutch",
    "n03146219": "cuirass", "n03160309": "dam", "n03179701": "desk",
    "n03180011": "desktop computer", "n03187595": "dial telephone", "n03188531": "diaper",
    "n03196217": "digital clock", "n03197337": "digital watch", "n03201208": "dining table",
    "n03207743": "dishrag", "n03207941": "dishwasher", "n03208938": "disk brake",
    "n03216828": "dock", "n03218198": "dogsled", "n03220513": "dome",
    "n03223299": "doormat", "n03240683": "drilling platform", "n03249569": "drum",
    "n03250847": "drumstick", "n03255030": "dumbbell", "n03259280": "Dutch oven",
    "n03271574": "electric fan", "n03272010": "electric guitar", "n03272562": "electric locomotive",
    "n03290653": "entertainment center", "n03291819": "envelope", "n03297495": "espresso maker",
    "n03314780": "face powder", "n03325584": "feather boa", "n03337140": "file",
    "n03344393": "fireboat", "n03345487": "fire engine", "n03347037": "fire screen",
    "n03355925": "flagpole", "n03372029": "flute", "n03376595": "folding chair",
    "n03379051": "football helmet", "n03384352": "forklift", "n03388043": "fountain",
    "n03388183": "fountain pen", "n03388549": "four-poster", "n03393912": "freight car",
    "n03394916": "French horn", "n03400231": "frying pan", "n03404251": "fur coat",
    "n03417042": "garbage truck", "n03424325": "gasmask", "n03425413": "gas pump",
    "n03443371": "goblet", "n03444034": "go-kart", "n03445777": "golf ball",
    "n03445924": "golfcart", "n03447447": "gondola", "n03447721": "gong",
    "n03450230": "gown", "n03452741": "grand piano", "n03457902": "greenhouse",
    "n03459775": "grille", "n03461385": "grocery store", "n03467068": "guillotine",
    "n03476684": "hair slide", "n03476991": "hair spray", "n03478589": "half track",
    "n03481172": "hammer", "n03482405": "hamper", "n03483316": "hand blower",
    "n03485407": "hand-held computer", "n03485794": "handkerchief", "n03492542": "hard disc",
    "n03494278": "harmonica", "n03495258": "harp", "n03496892": "harvester",
    "n03498962": "hatchet", "n03527444": "holster", "n03529860": "home theater",
    "n03530642": "honeycomb", "n03532672": "hook", "n03534580": "hoopskirt",
    "n03535780": "horizontal bar", "n03538406": "horse cart", "n03544143": "hourglass",
    "n03584254": "iPod", "n03584829": "iron", "n03590841": "jack-o-lantern",
    "n03594734": "jean", "n03594945": "jeep", "n03595614": "jersey",
    "n03598930": "jigsaw puzzle", "n03599486": "jinrikisha", "n03602883": "joystick",
    "n03617480": "kimono", "n03623198": "knee pad", "n03627232": "knot",
    "n03630383": "lab coat", "n03633091": "ladle", "n03637318": "lampshade",
    "n03642806": "laptop", "n03649909": "lawn mower", "n03657121": "lens cap",
    "n03658185": "letter opener", "n03661043": "library", "n03662601": "lifeboat",
    "n03666591": "lighter", "n03670208": "limousine", "n03673027": "liner",
    "n03676483": "lipstick", "n03680355": "Loafer", "n03690938": "lotion",
    "n03691459": "loudspeaker", "n03692522": "loupe", "n03697007": "lumbermill",
    "n03706229": "magnetic compass", "n03709823": "mailbag", "n03710193": "mailbox",
    "n03710637": "maillot", "n03710721": "maillot", "n03717622": "manhole cover",
    "n03720891": "maraca", "n03721384": "marimba", "n03724870": "mask",
    "n03729826": "matchstick", "n03733131": "maypole", "n03733281": "maze",
    "n03733805": "measuring cup", "n03742115": "medicine chest", "n03743016": "megalith",
    "n03759954": "microphone", "n03761084": "microwave", "n03763968": "military uniform",
    "n03764736": "milk can", "n03769881": "minibus", "n03770439": "miniskirt",
    "n03770679": "minivan", "n03773504": "missile", "n03775071": "mitten",
    "n03775546": "mixing bowl", "n03776460": "mobile home", "n03777568": "Model T",
    "n03777754": "modem", "n03781244": "monastery", "n03782006": "monitor",
    "n03785016": "moped", "n03786901": "mortar", "n03787032": "mortarboard",
    "n03788195": "mosque", "n03788365": "mosquito net", "n03791053": "motor scooter",
    "n03792782": "mountain bike", "n03792972": "mountain tent", "n03793489": "mouse",
    "n03794056": "mousetrap", "n03796401": "moving van", "n03803284": "muzzle",
    "n03804744": "nail", "n03814639": "neck brace", "n03814906": "necklace",
    "n03825788": "nipple", "n03832673": "notebook", "n03837869": "obelisk",
    "n03838899": "oboe", "n03840681": "ocarina", "n03841143": "odometer",
    "n03843555": "oil filter", "n03854065": "organ", "n03857828": "oscilloscope",
    "n03866082": "overskirt", "n03868242": "oxcart", "n03868863": "oxygen mask",
    "n03871628": "packet", "n03873416": "paddle", "n03874293": "paddlewheel",
    "n03874599": "padlock", "n03876231": "paintbrush", "n03877472": "pajama",
    "n03877845": "palace", "n03884397": "panpipe", "n03887697": "paper towel",
    "n03888257": "parachute", "n03888605": "parallel bars", "n03891251": "park bench",
    "n03891332": "parking meter", "n03895866": "passenger car", "n03899768": "patio",
    "n03902125": "pay-phone", "n03903868": "pedestal", "n03908618": "pencil box",
    "n03908714": "pencil sharpener", "n03916031": "perfume", "n03920288": "Petri dish",
    "n03924679": "photocopier", "n03929660": "pick", "n03929855": "pickelhaube",
    "n03930313": "picket fence", "n03930630": "pickup", "n03933933": "pier",
    "n03935335": "piggy bank", "n03937543": "pill bottle", "n03938244": "pillow",
    "n03942813": "ping-pong ball", "n03944341": "pinwheel", "n03947888": "pirate",
    "n03950228": "pitcher", "n03954731": "plane", "n03956157": "planetarium",
    "n03958227": "plastic bag", "n03961711": "plate rack", "n03967562": "plow",
    "n03970156": "plunger", "n03976467": "Polaroid camera", "n03976657": "pole",
    "n03977966": "police van", "n03980874": "poncho", "n03982430": "pool table",
    "n03983396": "pop bottle", "n03991062": "pot", "n03992509": "potter wheel",
    "n03995372": "power drill", "n03998194": "prayer rug", "n04004767": "printer",
    "n04005630": "prison", "n04008634": "projectile", "n04009552": "projector",
    "n04019541": "puck", "n04023962": "punching bag", "n04026417": "purse",
    "n04033901": "quill", "n04033995": "quilt", "n04037443": "racer",
    "n04039381": "racket", "n04040759": "radiator", "n04041544": "radio",
    "n04044716": "radio telescope", "n04049303": "rain barrel", "n04065272": "recreational vehicle",
    "n04067472": "reel", "n04069434": "reflex camera", "n04070727": "refrigerator",
    "n04074963": "remote control", "n04081281": "restaurant", "n04082710": "revolver",
    "n04086273": "rifle", "n04090263": "rocking chair", "n04099969": "rotisserie",
    "n04111531": "rubber eraser", "n04116512": "rugby ball", "n04118538": "rule",
    "n04118776": "running shoe", "n04120489": "safe", "n04125021": "safety pin",
    "n04127249": "saltshaker", "n04131690": "sandal", "n04133789": "sarong",
    "n04136333": "sax", "n04141076": "scabbard", "n04141327": "scale",
    "n04141975": "school bus", "n04146614": "schooner", "n04147183": "scoreboard",
    "n04149813": "screen", "n04152593": "screw", "n04153751": "screwdriver",
    "n04154565": "seat belt", "n04162706": "sewing machine", "n04179913": "shield",
    "n04192698": "shoe shop", "n0419352": "shoji", "n04200800": "shopping basket",
    "n04201297": "shopping cart", "n04204238": "shovel", "n04204347": "shower cap",
    "n04208210": "shower curtain", "n04209133": "ski", "n04209239": "ski mask",
    "n04228054": "sleeping bag", "n04229816": "slide rule", "n04235860": "sliding door",
    "n04238763": "slot", "n04239074": "snorkel", "n04243546": "snowmobile",
    "n04251144": "snowplow", "n04252077": "soap dispenser", "n04252225": "soccer ball",
    "n04254120": "sock", "n04254680": "solar dish", "n04254777": "sombrero",
    "n04258138": "soup bowl", "n04259630": "space bar", "n04261696": "space shuttle",
    "n04263257": "space heater", "n04265275": "spatula", "n04266014": "speedboat",
    "n04270147": "spider web", "n04273569": "spindle", "n04275548": "sports car",
    "n04277352": "spotlight", "n04285008": "stage", "n04286575": "steam locomotive",
    "n04296562": "steel arch bridge", "n04310018": "stethoscope", "n04311004": "stole",
    "n04311174": "stone wall", "n04317175": "stopwatch", "n04325704": "stove",
    "n04326547": "strainer", "n04328186": "streetcar", "n04330267": "stretcher",
    "n04332243": "studio couch", "n04335435": "stupa", "n04336792": "submarine",
    "n04344873": "suit", "n04346328": "sundial", "n04347754": "sunglass",
    "n04350905": "sunglasses", "n04355338": "sunscreen", "n04355933": "suspension bridge",
    "n04356056": "swab", "n04357314": "sweatshirt", "n04366367": "swing",
    "n04370456": "switch", "n04371430": "syringe", "n04371774": "table lamp",
    "n04372370": "tank", "n04376876": "tape player", "n04380533": "teapot",
    "n04389033": "teddy", "n04392985": "television", "n04398044": "tennis ball",
    "n04399382": "thatch", "n04404412": "theater curtain", "n04409515": "thimble",
    "n04417672": "thresher", "n04418357": "throne", "n04423845": "tile roof",
    "n04428191": "toaster", "n04429376": "tobacco shop", "n04435653": "totem pole",
    "n04442312": "tow truck", "n04443257": "toyshop", "n04447861": "tractor",
    "n04456115": "trailer truck", "n04458633": "tray", "n04461696": "trench coat",
    "n04462240": "tricycle", "n04465501": "trimaran", "n04467665": "tripod",
    "n04476259": "triumphal arch", "n04479046": "trolleybus", "n04482393": "trombone",
    "n04483307": "tub", "n04485082": "turnstile", "n04486054": "typewriter keyboard",
    "n04487081": "umbrella", "n04487394": "unicycle", "n04493381": "upright",
    "n04501370": "vacuum", "n04505470": "vase", "n04507155": "vault",
    "n04509417": "velvet", "n04515003": "vending machine", "n04517823": "vestment",
    "n04522168": "viaduct", "n04523525": "violin", "n04525038": "volleyball",
    "n04525305": "waffle iron", "n04532106": "wall clock", "n04532670": "wallet",
    "n04536866": "wardrobe", "n04540053": "warplane", "n04542943": "washer",
    "n04548280": "water bottle", "n04548362": "water jug", "n04550184": "water tower",
    "n04552348": "whiskey jug", "n04553703": "whistle", "n04554684": "wig",
    "n04557648": "window screen", "n04560804": "window shade", "n04562935": "Windsor tie",
    "n04579145": "wine bottle", "n04579432": "wing", "n04584207": "wok",
    "n04589890": "wooden spoon", "n04590129": "wool", "n04591157": "word processor",
    "n04591713": "worm fence", "n04592741": "wreck", "n04596742": "yawl",
    "n04597913": "yurt", "n04599235": "web site", "n04604644": "comic book",
    "n04606251": "crossword puzzle", "n04612504": "yellow lady slipper",
    "n06359193": "web site", "n06596364": "comic book", "n07056680": "crossword puzzle",
    "n07057751": "traffic light", "n07248320": "book jacket", "n07579787": "plate",
    "n07583066": "guacamole", "n07584110": "consomme", "n07590611": "hot pot",
    "n07613480": "trifle", "n07614500": "ice cream", "n07615774": "ice lolly",
    "n07684084": "French loaf", "n07693725": "bagel", "n07695742": "pretzel",
    "n07697313": "cheeseburger", "n07697537": "hotdog", "n07711569": "mashed potato",
    "n07714571": "head cabbage", "n07714990": "broccoli", "n07715103": "cauliflower",
    "n07716358": "zucchini", "n07716906": "spaghetti squash", "n07717410": "acorn squash",
    "n07717556": "butternut squash", "n07718472": "cucumber", "n07718747": "artichoke",
    "n07720875": "bell pepper", "n07730033": "cardoon", "n07734744": "mushroom",
    "n07742313": "Granny Smith", "n07745940": "strawberry", "n07747607": "orange",
    "n07749582": "lemon", "n07753113": "fig", "n07753275": "pineapple",
    "n07753592": "banana", "n07754684": "jackfruit", "n07760859": "custard apple",
    "n07768694": "pomegranate", "n07802026": "hay", "n07831146": "carbonara",
    "n07836838": "chocolate sauce", "n07860988": "dough", "n07871810": "meat loaf",
    "n07873807": "pizza", "n07875152": "potpie", "n07880968": "burrito",
    "n07892512": "red wine", "n07920052": "espresso", "n07930864": "cup",
    "n07932039": "eggnog", "n09193705": "alp", "n09229709": "bubble",
    "n09246464": "cliff", "n09256479": "coral reef", "n09288635": "geyser",
    "n09332890": "lakeside", "n09399592": "promontory", "n09421951": "sandbar",
    "n09428293": "seashore", "n09468604": "valley", "n09472597": "volcano",
    "n09835506": "ballplayer", "n10148035": "groom", "n10565667": "scuba diver",
    "n11879895": "rapeseed", "n11939491": "daisy", "n12057211": "yellow ladyslipper",
    "n12144580": "corn", "n12267677": "acorn", "n12620546": "hip",
    "n12768682": "buckeye", "n12985857": "coral fungus", "n12998815": "agaric",
    "n13037406": "gyromitra", "n13040303": "stinkhorn", "n13044778": "earthstar",
    "n13052670": "hen-of-the-woods", "n13054560": "bolete", "n13133613": "ear",
    "n15075141": "toilet tissue",
}
# fmt: on


def build_text_prompts(dataset, template="a photo of a {classname}"):
    """
    Build text prompts for each class in an ImageFolder dataset.
    Maps synset folder names (e.g. 'n01443537') to English names (e.g. 'goldfish').
    Falls back to cleaned folder name if synset is not in the lookup table.
    Returns a list of strings indexed by class index (same order as dataset.classes).
    """
    prompts = []
    unknown = []
    for cls in dataset.classes:
        if cls in IMAGENET_SYNSET_TO_NAME:
            name = IMAGENET_SYNSET_TO_NAME[cls]
        else:
            # Fallback: clean up the folder name
            name = cls.replace("_", " ").replace("-", " ")
            unknown.append(cls)
        prompts.append(template.format(classname=name))

    if unknown:
        logging.getLogger(__name__).warning(
            f"build_text_prompts: {len(unknown)} classes not found in synset mapping "
            f"(e.g. {unknown[:3]}). Falling back to folder names for those."
        )
    return prompts



# --------------------------------------------------------------------------- #
#  LoRA Linear                                                                  #
# --------------------------------------------------------------------------- #

class LoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear with a low-rank adapter:
        y = W_frozen(x) + scaling * B @ A @ x
    Only A and B are learnable.
    lora_A/B are explicitly created on the same device & dtype as the
    original weight so that DDP sees a homogeneous parameter set.
    """
    def __init__(self, original_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.original_linear = original_linear
        for p in self.original_linear.parameters():
            p.requires_grad = False

        self.r = r
        self.scaling = alpha / r
        in_f = original_linear.in_features
        out_f = original_linear.out_features

        # Inherit device & dtype from the frozen weight so all params are co-located
        ref = original_linear.weight
        self.lora_A = nn.Parameter(
            torch.empty(r, in_f, device=ref.device, dtype=ref.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(out_f, r, device=ref.device, dtype=ref.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def out_features(self):
        return self.original_linear.out_features

    @property
    def in_features(self):
        return self.original_linear.in_features

    def forward(self, x):
        return self.original_linear(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling


# --------------------------------------------------------------------------- #
#  Learnable Hard Mask                                                          #
# --------------------------------------------------------------------------- #

class LearnableGateMask(nn.Module):
    """
    Learnable binary mask for ONE set of gate channels, using
    Straight-Through Estimator (STE):
        forward  → hard 0/1 mask
        backward → gradient through sigmoid
    """
    def __init__(self, hidden_size: int, init_value: float = 5.0, threshold: float = 0.05):
        super().__init__()
        self.threshold = threshold
        self.mask_scores = nn.Parameter(torch.full((hidden_size,), init_value))

    def get_mask(self):
        soft = torch.sigmoid(self.mask_scores)
        hard = (soft >= self.threshold).float()
        return hard - soft.detach() + soft  # STE

    def get_soft(self):
        return torch.sigmoid(self.mask_scores)

    def get_stats(self, label=""):
        with torch.no_grad():
            soft = torch.sigmoid(self.mask_scores)
            alive = (soft >= self.threshold).float().sum().item()
        return {"label": label, "alive": alive, "total": self.mask_scores.numel()}


# --------------------------------------------------------------------------- #
#  LoRA + Mask injection for SD3                                                #
# --------------------------------------------------------------------------- #

def _out_features_is_six_way(norm_module):
    """
    Returns True if norm_module.linear outputs exactly 6 equal chunks (gate layout).
    AdaLayerNormZero    → linear: (emb_dim → 6 * hidden): True
    AdaLayerNormZeroSingle → linear: (emb_dim → 3 * hidden): False
    Using shape instead of isinstance avoids import / version fragility.
    """
    if not hasattr(norm_module, "linear"):
        return False
    return norm_module.linear.out_features % 6 == 0


def inject_lora_sd3(transformer, lora_rank, lora_alpha, logger):
    """
    Inject LoRA into AdaLayerNormZero.linear layers inside each JointTransformerBlock.
    Both the image stream (norm1) and text stream (norm1_context) are targeted.
    Returns list of LoRA parameters.
    """
    lora_params = []
    count = 0

    for i, block in enumerate(transformer.transformer_blocks):
        # Image stream: norm1 is AdaLayerNormZero → outputs 6 chunks
        if hasattr(block, "norm1") and hasattr(block.norm1, "linear"):
            orig = block.norm1.linear
            block.norm1.linear = LoRALinear(orig, r=lora_rank, alpha=lora_alpha)
            lora_params.extend([block.norm1.linear.lora_A, block.norm1.linear.lora_B])
            count += 1

        # Text stream: norm1_context is AdaLayerNormZero or AdaLayerNormZeroSingle
        if hasattr(block, "norm1_context") and hasattr(block.norm1_context, "linear"):
            orig = block.norm1_context.linear
            block.norm1_context.linear = LoRALinear(orig, r=lora_rank, alpha=lora_alpha)
            lora_params.extend([block.norm1_context.linear.lora_A,
                                 block.norm1_context.linear.lora_B])
            count += 1

    logger.info(f"Injected LoRA (r={lora_rank}, alpha={lora_alpha}) into {count} Linear layers.")
    logger.info(f"LoRA parameters: {sum(p.numel() for p in lora_params):,}")
    return lora_params


def create_gate_masks_sd3(transformer, init_value=5.0, threshold=0.05, device="cpu"):
    """
    Create one LearnableGateMask per gate channel per block.
    Gate dimension is inferred from the linear layer: out_features // 6.
    Blocks whose linear outputs are NOT divisible by 6 (e.g. AdaLayerNormZeroSingle
    with 3-way output) are silently skipped.
    Returns:
        mask_dict: {block_idx: {"img_msa": mask, "img_mlp": mask, ...}}
        mask_params: flat list of all mask_scores tensors
    """
    mask_dict = {}
    mask_params = []
    logger = logging.getLogger(__name__)

    for i, block in enumerate(transformer.transformer_blocks):
        entry = {}

        # --- Image stream (norm1) ---
        if hasattr(block, "norm1") and _out_features_is_six_way(block.norm1):
            gate_dim = block.norm1.linear.out_features // 6
            e_img_msa = LearnableGateMask(gate_dim, init_value, threshold).to(device)
            e_img_mlp = LearnableGateMask(gate_dim, init_value, threshold).to(device)
            entry["img_msa"] = e_img_msa
            entry["img_mlp"] = e_img_mlp
            mask_params.extend([e_img_msa.mask_scores, e_img_mlp.mask_scores])

        # --- Text stream (norm1_context) — only if 6-way output ---
        if hasattr(block, "norm1_context") and _out_features_is_six_way(block.norm1_context):
            gate_dim = block.norm1_context.linear.out_features // 6
            e_txt_msa = LearnableGateMask(gate_dim, init_value, threshold).to(device)
            e_txt_mlp = LearnableGateMask(gate_dim, init_value, threshold).to(device)
            entry["txt_msa"] = e_txt_msa
            entry["txt_mlp"] = e_txt_mlp
            mask_params.extend([e_txt_msa.mask_scores, e_txt_mlp.mask_scores])

        mask_dict[i] = entry

    total_mask_params = sum(p.numel() for p in mask_params)
    logger.info(f"Created gate masks for {len(mask_dict)} blocks, "
                f"{total_mask_params:,} mask parameters.")
    return mask_dict, mask_params


def register_mask_hooks_sd3(transformer, mask_dict):
    """
    Hook into AdaLayerNormZero.linear outputs to intercept and mask gate channels.
    Only registers hooks for blocks that have 6-way linear output (skips 3-way single blocks).
    """
    handles = []

    for i, block in enumerate(transformer.transformer_blocks):
        entry = mask_dict.get(i, {})

        # --- Image stream hook ---
        if hasattr(block, "norm1") and "img_msa" in entry:
            img_msa_mask = entry["img_msa"]
            img_mlp_mask = entry["img_mlp"]

            def make_img_hook(msa_m, mlp_m):
                def hook(module, inp, out):
                    chunks = list(out.chunk(6, dim=-1))
                    gate_dtype = chunks[2].dtype
                    chunks[2] = chunks[2] * msa_m.get_mask().to(dtype=gate_dtype).unsqueeze(0)  # gate_msa
                    chunks[5] = chunks[5] * mlp_m.get_mask().to(dtype=gate_dtype).unsqueeze(0)  # gate_mlp
                    return torch.cat(chunks, dim=-1)
                return hook

            h = block.norm1.linear.register_forward_hook(
                make_img_hook(img_msa_mask, img_mlp_mask)
            )
            handles.append(h)

        # --- Text stream hook (only 6-way blocks) ---
        if hasattr(block, "norm1_context") and "txt_msa" in entry:
            txt_msa_mask = entry["txt_msa"]
            txt_mlp_mask = entry["txt_mlp"]

            def make_txt_hook(msa_m, mlp_m):
                def hook(module, inp, out):
                    chunks = list(out.chunk(6, dim=-1))
                    gate_dtype = chunks[2].dtype
                    chunks[2] = chunks[2] * msa_m.get_mask().to(dtype=gate_dtype).unsqueeze(0)
                    chunks[5] = chunks[5] * mlp_m.get_mask().to(dtype=gate_dtype).unsqueeze(0)
                    return torch.cat(chunks, dim=-1)
                return hook

            h = block.norm1_context.linear.register_forward_hook(
                make_txt_hook(txt_msa_mask, txt_mlp_mask)
            )
            handles.append(h)

    return handles


# --------------------------------------------------------------------------- #
#  Sparsity loss & stats                                                        #
# --------------------------------------------------------------------------- #

def compute_mask_sparsity_loss(mask_dict):
    total, count = 0.0, 0
    for entry in mask_dict.values():
        for mask_mod in entry.values():
            total += mask_mod.get_soft().mean()
            count += 1
    return total / max(count, 1)


def compute_mask_stats(mask_dict):
    """Aggregate mask statistics across all blocks (size-agnostic)."""
    total_alive, total_all = 0, 0
    for entry in mask_dict.values():
        for mask_mod in entry.values():
            s = mask_mod.get_stats()
            total_alive += s["alive"]
            total_all += s["total"]
    pruned_pct = 100.0 * (1 - total_alive / max(total_all, 1))
    return {"alive": total_alive, "total": total_all, "pruned%": pruned_pct}


def get_trainable_state_dict(transformer, mask_dict):
    sd = OrderedDict()
    for name, param in transformer.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            sd[name] = param.data.clone()
    for i, entry in mask_dict.items():
        for key, mask_mod in entry.items():
            sd[f"mask.{i}.{key}"] = mask_mod.mask_scores.data.clone()
    return sd


# --------------------------------------------------------------------------- #
#  Flow Matching Loss (SD3 Rectified Flow)                                      #
# --------------------------------------------------------------------------- #

def flow_matching_loss(transformer, latents, timesteps, prompt_embeds,
                       pooled_prompt_embeds, device):
    """
    Compute flow matching (rectified flow) loss:
        z_t  = (1 - t) * x0 + t * eps
        v_gt = eps - x0
        loss = MSE(model(z_t, t, text_emb), v_gt)
    """
    bsz = latents.shape[0]
    t = timesteps  # (B,), in [0, 1]

    eps = torch.randn_like(latents)
    t_expanded = t[:, None, None, None]

    # Interpolate between clean latent and noise
    z_t = (1.0 - t_expanded) * latents + t_expanded * eps

    # SD3 expects timestep in [0, 1000]
    t_for_model = (t * 1000).long()

    # Ground-truth velocity field
    v_gt = eps - latents

    # Model forward
    v_pred = transformer(
        hidden_states=z_t,
        timestep=t_for_model,
        encoder_hidden_states=prompt_embeds,
        pooled_projections=pooled_prompt_embeds,
        return_dict=False,
    )[0]

    return F.mse_loss(v_pred.float(), v_gt.float())


# --------------------------------------------------------------------------- #
#  Text embedding cache (pre-compute once for all 1000 classes)                 #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def build_text_embedding_cache(prompts, text_encoders, tokenizers, device, logger):
    """
    Pre-compute (prompt_embeds, pooled_prompt_embeds) for each class prompt.
    SD3 uses: CLIP-L (enc1), CLIP-G (enc2), T5 (enc3).

    Returns:
        cache: list of (prompt_embeds, pooled_prompt_embeds) for each class index.
    """
    logger.info(f"Pre-computing text embeddings for {len(prompts)} classes...")
    enc1, enc2, enc3 = text_encoders
    tok1, tok2, tok3 = tokenizers

    cache = []
    for i, prompt in enumerate(prompts):
        # CLIP-L
        inp1 = tok1([prompt], padding="max_length", max_length=77,
                    truncation=True, return_tensors="pt").to(device)
        out1 = enc1(**inp1, output_hidden_states=True)
        emb1 = out1.hidden_states[-2]                    # (1, 77, 768)
        pool1 = out1[0]                                   # (1, 768) pooled

        # CLIP-G
        inp2 = tok2([prompt], padding="max_length", max_length=77,
                    truncation=True, return_tensors="pt").to(device)
        out2 = enc2(**inp2, output_hidden_states=True)
        emb2 = out2.hidden_states[-2]                    # (1, 77, 1280)
        pool2 = out2[0]                                   # (1, 1280) pooled

        # T5
        inp3 = tok3([prompt], padding="max_length", max_length=256,
                    truncation=True, return_tensors="pt").to(device)
        out3 = enc3(**inp3, output_hidden_states=True)
        emb3 = out3.hidden_states[-1]                    # (1, 256, 4096)

        # SD3 concatenates CLIP-L + CLIP-G along sequence dim, then pads to match T5
        clip_emb = torch.cat([emb1, emb2], dim=-1)       # (1, 77, 768+1280)
        clip_emb = F.pad(clip_emb, (0, emb3.shape[-1] - clip_emb.shape[-1]))
        prompt_emb = torch.cat([clip_emb, emb3], dim=1)  # (1, 77+256, 4096)
        pooled = torch.cat([pool1, pool2], dim=-1)        # (1, 768+1280)

        cache.append((prompt_emb.cpu(), pooled.cpu()))
        if (i + 1) % 100 == 0:
            logger.info(f"  [{i+1}/{len(prompts)}] embeddings computed.")

    logger.info("Text embedding cache ready.")
    return cache


def get_batch_text_embeddings(class_indices, cache, device):
    """
    Gather cached embeddings for a batch of class indices.
    Returns (prompt_embeds [B, seq, d], pooled [B, d]).
    """
    embeds = [cache[idx][0] for idx in class_indices.tolist()]
    pooled = [cache[idx][1] for idx in class_indices.tolist()]
    return (torch.cat(embeds, dim=0).to(device),
            torch.cat(pooled, dim=0).to(device))


# --------------------------------------------------------------------------- #
#  Sampling (per-epoch visualization)                                           #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def sample_images_sd3(transformer, vae, text_cache, device, epoch,
                      sample_dir, num_steps=20, cfg_scale=5.0, seed=42):
    """
    Generate a 2x2 grid of sample images using fixed prompts and save to disk.
    Uses simple DDIM-like denoising over the flow trajectory.
    """
    from diffusers import FlowMatchEulerDiscreteScheduler

    # Fixed prompts indices from text cache (golden retriever, macaw, cat, dog)
    class_indices = [207, 88, 281, 263]
    n = len(class_indices)

    torch.manual_seed(seed)
    # SD3 latent shape: (B, 16, H/8, W/8) — 512px → 64x64 latent
    latent_h = latent_w = 64
    z = torch.randn(n, 16, latent_h, latent_w, device=device, dtype=torch.bfloat16)

    prompt_embeds, pooled_embeds = get_batch_text_embeddings(
        torch.tensor(class_indices), text_cache, device
    )
    prompt_embeds = prompt_embeds.to(dtype=torch.bfloat16)
    pooled_embeds = pooled_embeds.to(dtype=torch.bfloat16)

    # Simple Euler flow ODE integration (t: 1 → 0)
    timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
    dt = timesteps[0] - timesteps[1]

    transformer.eval()
    for step_idx in range(num_steps):
        t = timesteps[step_idx]
        t_batch = t.expand(n)
        t_model = (t_batch * 1000).long()

        v = transformer(
            hidden_states=z,
            timestep=t_model,
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]
        z = z - dt * v  # Euler step: z_t → z_{t - dt}

    # Decode latents
    # SD3 VAE scale factor: 1/1.5305
    decoded = vae.decode(z / 1.5305).sample
    save_path = os.path.join(sample_dir, f"epoch_{epoch:04d}.png")
    save_image(decoded, save_path, nrow=2, normalize=True, value_range=(-1, 1))
    return save_path


# --------------------------------------------------------------------------- #
#  Helpers                                                                      #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    ema_p = OrderedDict(ema_model.named_parameters())
    model_p = OrderedDict(model.named_parameters())
    for name, param in model_p.items():
        if name in ema_p:
            ema_p[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag


def cleanup():
    dist.destroy_process_group()


def create_logger(logging_dir):
    if dist.get_rank() == 0:
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(),
                      logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def center_crop_arr(pil_image, image_size):
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )
    arr = np.array(pil_image)
    cy = (arr.shape[0] - image_size) // 2
    cx = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[cy:cy + image_size, cx:cx + image_size])


# --------------------------------------------------------------------------- #
#  Main                                                                         #
# --------------------------------------------------------------------------- #

def main(args):
    assert torch.cuda.is_available()

    # ---- DDP ----
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert args.global_batch_size % world_size == 0
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * world_size + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Rank {rank}/{world_size}, device {device}, seed {seed}")

    # ---- Experiment folder ----
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)
        exp_idx = len(glob(f"{args.results_dir}/*"))
        exp_dir = (f"{args.results_dir}/{exp_idx:03d}-SD3-HardMask"
                   f"-r{args.lora_rank}-λ{args.lambda_sparse}")
        ckpt_dir = f"{exp_dir}/checkpoints"
        sample_dir = f"{exp_dir}/samples"
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(sample_dir, exist_ok=True)
        logger = create_logger(exp_dir)
        logger.info(f"Experiment: {exp_dir}")
    else:
        logger = create_logger(None)
        exp_dir = ckpt_dir = sample_dir = None

    # ---- Load SD3 pipeline (rank 0 downloads, all ranks load) ----
    logger.info(f"Loading SD3 from {args.sd3_path} ...")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.sd3_path,
        torch_dtype=torch.bfloat16,
    )

    transformer = pipe.transformer.to(device)          # SD3Transformer2DModel
    vae         = pipe.vae.to(device)
    text_enc1   = pipe.text_encoder.to(device)         # CLIP-L
    text_enc2   = pipe.text_encoder_2.to(device)       # CLIP-G
    text_enc3   = pipe.text_encoder_3.to(device)       # T5
    tok1, tok2, tok3 = pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3

    # Freeze everything
    for m in [transformer, vae, text_enc1, text_enc2, text_enc3]:
        requires_grad(m, False)

    hidden_size = transformer.transformer_blocks[0].norm1.linear.out_features // 6

    logger.info(f"SD3 hidden_size: {hidden_size}, "
                f"transformer blocks: {len(transformer.transformer_blocks)}")

    # ---- Inject LoRA ----
    lora_params = inject_lora_sd3(
        transformer, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, logger=logger
    )

    # ---- Gate masks ----
    mask_dict, mask_params = create_gate_masks_sd3(
        transformer,
        init_value=args.mask_init,
        threshold=args.mask_threshold,
        device=device,
    )

    # ---- Hooks ----
    hook_handles = register_mask_hooks_sd3(transformer, mask_dict)
    logger.info(f"Registered {len(hook_handles)} gate hooks.")

    # ---- Parameter summary ----
    total_p = sum(p.numel() for p in transformer.parameters())
    lora_p  = sum(p.numel() for p in lora_params)
    mask_p  = sum(p.numel() for p in mask_params)
    logger.info(f"Transformer total params: {total_p:,}")
    logger.info(f"LoRA params:              {lora_p:,}")
    logger.info(f"Mask params:              {mask_p:,}")
    logger.info(f"Trainable total:          {lora_p + mask_p:,} "
                f"({100.0 * (lora_p + mask_p) / total_p:.3f}%)")

    # ---- EMA & DDP ----
    ema = deepcopy(transformer).to(device)
    requires_grad(ema, False)
    transformer = DDP(transformer, device_ids=[rank])

    # ---- Optimizer ----
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": args.lr},
         {"params": mask_params, "lr": args.mask_lr}],
        weight_decay=args.weight_decay,
    )

    # ---- Data ----
    transform = transforms.Compose([
        transforms.Lambda(lambda img: center_crop_arr(img, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    dataset = ImageFolder(args.data_path, transform=transform)
    prompts = build_text_prompts(dataset)  # list of strings, len = num_classes

    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank,
        shuffle=True, seed=args.global_seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.global_batch_size // world_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    logger.info(f"Dataset: {len(dataset):,} images, {len(prompts)} classes")

    # ---- Pre-compute text embeddings for all classes (rank 0, then broadcast) ----
    # Only rank 0 computes; we distribute via a simple CPU cache
    if rank == 0:
        text_cache = build_text_embedding_cache(
            prompts, (text_enc1, text_enc2, text_enc3), (tok1, tok2, tok3),
            device, logger
        )
    dist.barrier()
    # Broadcast cache from rank 0 to all ranks
    # Simple approach: each rank builds its own cache (text encoders are frozen & small)
    if rank != 0:
        text_cache = build_text_embedding_cache(
            prompts, (text_enc1, text_enc2, text_enc3), (tok1, tok2, tok3),
            device, logger
        )

    # We no longer need text encoders in GPU memory after caching
    del text_enc1, text_enc2, text_enc3
    torch.cuda.empty_cache()

    # ---- Training prep ----
    update_ema(ema, transformer.module, decay=0)
    transformer.train()
    ema.eval()

    train_steps = 0
    log_steps = 0
    running_loss = 0.0
    running_diff_loss = 0.0
    running_mask_loss = 0.0
    start_time = time()

    logger.info(f"Training for {args.epochs} epochs, λ={args.lambda_sparse}...")

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        logger.info(f"Beginning epoch {epoch}...")

        for x, y in loader:
            x = x.to(device, dtype=torch.bfloat16)
            y = y.to(device)

            # Encode to latent
            with torch.no_grad():
                latents = vae.encode(x).latent_dist.sample()
                latents = latents * 1.5305  # SD3 VAE scaling factor

            # Sample timesteps ~ Uniform[0, 1]
            t = torch.rand(x.shape[0], device=device, dtype=torch.bfloat16)

            # Retrieve text embeddings for this batch
            prompt_embeds, pooled_embeds = get_batch_text_embeddings(y, text_cache, device)
            prompt_embeds = prompt_embeds.to(dtype=torch.bfloat16)
            pooled_embeds = pooled_embeds.to(dtype=torch.bfloat16)

            # Flow matching loss
            diff_loss = flow_matching_loss(
                transformer, latents, t, prompt_embeds, pooled_embeds, device
            )

            # Gate sparsity loss
            mask_loss = compute_mask_sparsity_loss(mask_dict)

            total_loss = diff_loss + args.lambda_sparse * mask_loss

            opt.zero_grad()
            total_loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(lora_params + mask_params, args.grad_clip)
            opt.step()
            update_ema(ema, transformer.module)

            # Logging
            running_loss      += total_loss.item()
            running_diff_loss += diff_loss.item()
            running_mask_loss += mask_loss.item()
            log_steps += 1
            train_steps += 1

            if train_steps % args.log_every == 0:
                torch.cuda.synchronize()
                end_time = time()
                sps = log_steps / (end_time - start_time)

                for val in [running_loss, running_diff_loss, running_mask_loss]:
                    t_val = torch.tensor(val / log_steps, device=device)
                    dist.all_reduce(t_val, op=dist.ReduceOp.SUM)
                    val = t_val.item() / world_size

                avg_l = running_loss / log_steps / world_size
                avg_d = running_diff_loss / log_steps / world_size
                avg_m = running_mask_loss / log_steps / world_size
                ms = compute_mask_stats(mask_dict)

                logger.info(
                    f"(step={train_steps:07d}) "
                    f"Loss: {avg_l:.4f}, "
                    f"Diff(FM): {avg_d:.4f}, "
                    f"Mask: {avg_m:.4f} (λ={args.lambda_sparse}), "
                    f"Pruned: {ms['pruned%']:.1f}%, "
                    f"Steps/s: {sps:.2f}"
                )

                running_loss = running_diff_loss = running_mask_loss = 0.0
                log_steps = 0
                start_time = time()

            # Per-block detail log
            if train_steps % (args.log_every * 10) == 0 and rank == 0:
                for i, entry in mask_dict.items():
                    parts = []
                    for key, mask_mod in entry.items():
                        s = mask_mod.get_stats()
                        parts.append(f"{key}={s['alive']:.0f}")
                    logger.info(f"  Block {i:2d}: {', '.join(parts)} / {hidden_size}")

            # Checkpoint
            if train_steps % args.ckpt_every == 0 and train_steps > 0 and rank == 0:
                ckpt = {
                    "trainable": get_trainable_state_dict(transformer.module, mask_dict),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                    "args": args,
                    "train_steps": train_steps,
                    "mask_stats": compute_mask_stats(mask_dict),
                }
                ckpt_path = f"{ckpt_dir}/{train_steps:07d}.pt"
                torch.save(ckpt, ckpt_path)
                logger.info(f"Saved checkpoint to {ckpt_path}")
            dist.barrier()

        # ---- Per-epoch sample generation (rank 0 only) ----
        if rank == 0:
            transformer.eval()
            save_path = sample_images_sd3(
                transformer=ema,
                vae=vae,
                text_cache=text_cache,
                device=device,
                epoch=epoch,
                sample_dir=sample_dir,
                num_steps=args.sample_steps,
                cfg_scale=args.sample_cfg_scale,
                seed=args.global_seed,
            )
            logger.info(f"Epoch {epoch} sample saved: {save_path}")
            transformer.train()
        dist.barrier()

    # ---- Final ----
    final = compute_mask_stats(mask_dict)
    logger.info("=" * 60)
    logger.info(f"Done. Pruned: {final['pruned%']:.1f}% "
                f"({final['total'] - final['alive']:.0f}/{final['total']} channels)")
    logger.info("=" * 60)
    cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SD3 Medium LoRA fine-tuning with learnable hard gate masks."
    )

    # Model
    parser.add_argument("--sd3-path", type=str,
                        default="/scratch/fs201038/wt93384/models/sd3-medium",
                        help="HuggingFace repo or local path to SD3 Medium.")
    parser.add_argument("--results-dir", type=str, default="results_sd3")

    # Data
    parser.add_argument("--data-path", type=str, default="/scratch/fs201038/wt93384/projects/compression_compensation/data/val",
                        help="Path to ImageFolder-style dataset.")
    parser.add_argument("--image-size", type=int, default=512,
                        help="Training image size. SD3 natively uses 512 or 1024.")

    # LoRA
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)

    # Hard mask
    parser.add_argument("--mask-init", type=float, default=5.0)
    parser.add_argument("--mask-threshold", type=float, default=0.01)
    parser.add_argument("--mask-lr", type=float, default=1e-2)

    # Sparsity
    parser.add_argument("--lambda-sparse", type=float, default=0.3)

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--global-batch-size", type=int, default=32,
                        help="SD3 is large — use smaller batch size (16-64).")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--ckpt-every", type=int, default=2000)

    # Sampling
    parser.add_argument("--sample-steps", type=int, default=20)
    parser.add_argument("--sample-cfg-scale", type=float, default=5.0)

    args = parser.parse_args()
    main(args)
