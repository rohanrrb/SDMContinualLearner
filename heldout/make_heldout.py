"""Build ImageNet32-embedding subsets for the held-out-vehicles experiment.
  .venv/bin/python -I heldout/make_heldout.py heldout/map_clsloc.txt
Writes data/ConvMixerEmbeddings/ImageNet32_{noveh,randctrl}/all_data_{train,test}.pt and heldout/classes.json.
Labels keep their original 0..999 ids (the 1000-way pretraining head is discarded before CL anyway)."""
import json, os, sys
import torch
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
names = {}
for l in open(sys.argv[1]):
    w, i, n = l.split(); names[int(i) - 1] = n
idx = {n: i for i, n in names.items()}
VEH = """airliner warplane wing airship balloon space_shuttle missile projectile
fireboat gondola speedboat lifeboat canoe yawl catamaran trimaran container_ship liner pirate
aircraft_carrier submarine wreck schooner amphibian paddlewheel
half_track tank freight_car passenger_car electric_locomotive steam_locomotive streetcar bullet_train trolleybus
ambulance beach_wagon cab convertible jeep limousine minivan Model_T racer sports_car go-kart golfcart
snowplow fire_engine garbage_truck pickup tow_truck trailer_truck moving_van police_van recreational_vehicle
tractor harvester thresher forklift school_bus minibus mobile_home snowmobile bobsled
moped motor_scooter mountain_bike bicycle-built-for-two tricycle unicycle
car_wheel car_mirror grille""".split()
assert all(v in idx for v in VEH), [v for v in VEH if v not in idx]
veh = sorted(idx[v] for v in VEH)

def prep(x):
    x = torch.relu(x); return x / x.norm(dim=1, keepdim=True)
xi, yi = torch.load("data/ConvMixerEmbeddings/ImageNet32/all_data_test.pt")
ci = torch.stack([prep(xi)[yi == c].mean(0) for c in range(1000)]); ci = ci / ci.norm(dim=1, keepdim=True)
xc, yc = torch.load("data/ConvMixerEmbeddings/CIFAR10/all_data_test.pt"); xc = prep(xc)
cc = torch.stack([xc[yc == c].mean(0) for c in range(10)]); cc = cc / cc.norm(dim=1, keepdim=True)
S = cc @ ci.T  # [10 cifar, 1000 imagenet]
near = set(S.topk(30, dim=1).indices.flatten().tolist())  # top-30 neighbours of any CIFAR class
g = torch.Generator().manual_seed(0)
pool = [c for c in range(1000) if c not in near and c not in veh]
ctrl = sorted(pool[i] for i in torch.randperm(len(pool), generator=g)[:len(veh)].tolist())

CN = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
def coverage(removed):
    keep = torch.ones(1000, dtype=torch.bool); keep[removed] = False
    out = {}
    for c in range(10):
        s = S[c].clone(); s[~keep] = -1; v, i = s.topk(3)
        out[CN[c]] = dict(max_sim=round(float(v[0]), 3), nearest=[names[int(j)] for j in i])
    return out
info = dict(vehicle_classes=[names[c] for c in veh], vehicle_ids=veh,
            control_classes=[names[c] for c in ctrl], control_ids=ctrl,
            coverage_full=coverage([]), coverage_noveh=coverage(veh), coverage_randctrl=coverage(ctrl))
json.dump(info, open("heldout/classes.json", "w"), indent=1)
print(len(veh), "vehicle classes;", len(ctrl), "control classes")
for k in ("coverage_full", "coverage_noveh", "coverage_randctrl"):
    print(k, {c: v["max_sim"] for c, v in info[k].items()})
print("noveh nearest:", {c: info["coverage_noveh"][c]["nearest"] for c in ['airplane', 'automobile', 'ship', 'truck']})
for tag, rem in (("noveh", veh), ("randctrl", ctrl)):
    d = f"data/ConvMixerEmbeddings/ImageNet32_{tag}"; os.makedirs(d, exist_ok=True)
    for split in ("train", "test"):
        x, y = torch.load(f"data/ConvMixerEmbeddings/ImageNet32/all_data_{split}.pt")
        m = ~torch.isin(y, torch.tensor(rem)) if hasattr(torch, "isin") else ~(y[:, None] == torch.tensor(rem)[None]).any(1)
        torch.save((x[m].clone(), y[m].clone()), f"{d}/all_data_{split}.pt")
        print(tag, split, int(m.sum()), "of", len(y))
