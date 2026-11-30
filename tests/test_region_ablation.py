from btt25.phone_word_inference import supported_emission_cache
from btt25.region_ablation import MODALITIES, REGIONS, conditions


def test_release_blocks_and_balanced_pair_masks():
    masks = conditions()
    assert len(masks) == 19
    assert not masks["intact"]
    for i, region in enumerate(REGIONS):
        for j, modality in enumerate(MODALITIES):
            start = 256 * j + 64 * i
            assert masks[f"{region}_{modality}"] == tuple(range(start, start + 64))
        assert masks[region][64:] == tuple(c + 256 for c in masks[region][:64])
    assert masks["tc"] == tuple(range(256))
    assert masks["sbp"] == tuple(range(256, 512))
    mixed = [masks[f"mixed{i}"] for i in range(1, 5)]
    assert sorted(c for mask in mixed for c in mask) == list(range(512))
    for mask in mixed:
        assert mask[64:] == tuple(c + 256 for c in mask[:64])
        assert [sum(c // 64 == i for c in mask[:64]) for i in range(4)] == [16] * 4


def test_region_cache_contract_rejects_wrong_mask_and_emission_cadence():
    contract = {"grid_ms": 20, "patch": 14, "stride": 4, "emission_ms": 80, "classes": 41, "blank": 0,
                "channels": list(conditions()["55b"]),
                "intervention": "zero released z-scores before smoothing and session mixing"}
    receipt = {"condition": "55b", "contract": contract}
    provenance = {"hashes": {"region_ablation.py": "code-hash"}}
    assert supported_emission_cache(receipt, provenance)
    contract["channels"] = list(conditions()["v6v"])
    assert not supported_emission_cache(receipt, provenance)
    contract.update(channels=list(conditions()["55b"]), emission_ms=40)
    assert not supported_emission_cache(receipt, provenance)
