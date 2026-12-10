import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tempfile
import types

import gradio as gr
import requests_cache

ROOT = os.environ.get("REFORGE_ROOT", "/run/media/pancho/MX500/cosas_linux/sd/reforge-dev")
DP_ROOT = os.environ.get("DP_ROOT", "/run/media/pancho/MX500/cosas_linux/sd/main/extensions/sd-dynamic-prompts")
EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_ranbooru(temp_user_dir):
    from modules import scripts

    prev_current = scripts.scripts_current
    scripts.scripts_current = types.SimpleNamespace(basedir=lambda: EXT_ROOT)
    try:
        spec = importlib.util.spec_from_file_location(
            "ranbooru_reforge_script", os.path.join(EXT_ROOT, "scripts", "ranbooru.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        scripts.scripts_current = prev_current

    mod.user_data_dir = temp_user_dir
    mod.user_search_dir = os.path.join(temp_user_dir, "search")
    mod.user_remove_dir = os.path.join(temp_user_dir, "remove")
    mod.user_credentials_dir = os.path.join(temp_user_dir, "credentials")
    os.makedirs(mod.user_search_dir, exist_ok=True)
    os.makedirs(mod.user_remove_dir, exist_ok=True)
    os.makedirs(mod.user_credentials_dir, exist_ok=True)
    mod.credentials_manager = mod.CredentialsManager(temp_user_dir)
    return mod


def _load_dynamic_prompts():
    if DP_ROOT not in sys.path:
        sys.path.insert(0, DP_ROOT)
    from sd_dynamic_prompts.dynamic_prompting import Script as DPExtensionScript
    from sd_dynamic_prompts.settings import on_ui_settings

    on_ui_settings()
    return DPExtensionScript


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)
        self.content = b""

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, payload_fn):
        self.payload_fn = payload_fn
        self.urls = []
        self.closed = False

    def get(self, url, headers=None, timeout=None, cookies=None):
        self.urls.append((url, timeout, cookies))
        return _FakeResponse(self.payload_fn(url))

    def close(self):
        self.closed = True


def _default_ranbooru_args(
    script,
    *,
    booru="safebooru",
    insert_position="Append (End)",
    tag_categories=None,
    exclude_attributes=None,
    chaos_mode="None",
    negative_mode="None",
    use_same_seed=False,
    use_cache=True,
    shuffle_tags=False,
    same_prompt=False,
    max_tags=100,
):
    return [
        True,  # enabled
        "",  # tags
        booru,
        insert_position,
        list(tag_categories) if tag_categories is not None else ["general", "character", "copyright"],
        list(exclude_attributes) if exclude_attributes is not None else [],
        True,  # remove_bad_tags
        5,  # max_pages
        False,  # change_dash
        same_prompt,
        True,  # fringe_benefits
        "",  # remove_tags
        False,  # use_img2img
        0.75,  # denoising
        False,  # use_last_img
        "Don't Change",  # change_background
        "Don't Change",  # change_color
        shuffle_tags,
        "",  # post_id
        False,  # mix_prompt
        2,  # mix_amount
        chaos_mode,
        negative_mode,
        0.5,  # chaos_amount
        1.0,  # limit_tags
        max_tags,
        "Random",  # sorting_order
        "All",  # mature_rating
        "",  # lora_folder
        1,  # lora_amount
        -1.0,  # lora_min
        1.0,  # lora_max
        False,  # lora_enabled
        "",  # lora_custom_weights
        False,  # lora_lock_prev
        False,  # use_ip
        False,  # use_search_txt
        False,  # use_remove_txt
        None,  # choose_search_txt
        None,  # choose_remove_txt
        False,  # crop_center
        False,  # use_deepbooru
        "Add Before",  # type_deepbooru
        use_same_seed,
        use_cache,
        "",  # api_key
        "",  # user_id
        False,  # save_credentials
    ]


def run_checks(temp_user_dir):
    mod = _load_ranbooru(temp_user_dir)
    script = mod.Script()

    # 1. Placeholder & position composition with clean commas
    assert (
        mod.compose_prompt("masterpiece, character_a, night, [ranbooru], style_b", "cafe, rain, sitting")
        == "masterpiece, character_a, night, cafe, rain, sitting, style_b"
    )
    assert (
        mod.compose_prompt(
            "[ranbooru:character], [ranbooru:general], style_b",
            "cafe, rain",
            category_tags={"character": "hatsune_miku", "general": "cafe, rain"},
        )
        == "hatsune_miku, cafe, rain, style_b"
    )
    assert (
        mod.compose_prompt(
            ", [ranbooru:character], cafe, [ranbooru:artist], ",
            "cafe",
            category_tags={"character": "", "artist": ""},
        )
        == "cafe"
    )
    assert mod.compose_prompt("base_style", "cafe, rain", position="Append (End)") == "base_style, cafe, rain"
    assert mod.compose_prompt("base_style", "cafe, rain", position="Prepend (Start)") == "cafe, rain, base_style"
    assert mod.compose_prompt("base_style", "cafe, rain", position="Replace") == "cafe, rain"

    # 2. Danbooru/e621 category extraction & filtering vs flat Safebooru
    danbooru_post = mod._attach_danbooru_categories(
        {
            "tag_string_general": "cafe rain sitting armchair long_hair blue_eyes",
            "tag_string_character": "char_alice",
            "tag_string_copyright": "series_alpha",
            "tag_string_artist": "artist_bob",
            "tag_string_meta": "highres",
        }
    )
    tags_gen_copy, cat_map = mod.select_post_tags(
        danbooru_post,
        enabled_categories=["general", "copyright"],
        exclude_attributes=["Hair & Eyes"],
        shuffle_tags=False,
    )
    assert tags_gen_copy == "cafe, rain, sitting, armchair, series_alpha"
    assert cat_map["character"] == "char_alice"
    assert cat_map["artist"] == "artist_bob"
    assert cat_map["meta"] == "highres"

    safebooru_post = mod._attach_flat_categories({"tags": "1girl cafe window chair ponytail school_uniform"})
    flat_tags, _ = mod.select_post_tags(
        safebooru_post,
        enabled_categories=["general"],
        exclude_attributes=["Hair & Eyes"],
        shuffle_tags=False,
    )
    assert flat_tags == "1girl, cafe, window, chair, school_uniform"

    # 3. Word-boundary attribute filters preserve non-matching words
    assert mod.matches_attribute_groups("long_hair", ["Hair & Eyes"]) is True
    assert mod.matches_attribute_groups("blue_eyes", ["Hair & Eyes"]) is True
    assert mod.matches_attribute_groups("ponytail", ["Hair & Eyes"]) is True
    assert mod.matches_attribute_groups("parted_bangs", ["Hair & Eyes"]) is True
    assert mod.matches_attribute_groups("chair", ["Hair & Eyes"]) is False
    assert mod.matches_attribute_groups("armchair", ["Hair & Eyes"]) is False
    assert mod.matches_attribute_groups("wheelchair", ["Hair & Eyes"]) is False
    assert mod.matches_attribute_groups("eyeglasses", ["Hair & Eyes"]) is False
    assert mod.matches_attribute_groups("short_sleeves", ["Body & Physique"]) is False
    assert mod.matches_attribute_groups("large_breasts", ["Body & Physique"]) is True
    assert mod.matches_attribute_groups("school_uniform", ["Clothing"]) is True
    assert mod.matches_attribute_groups("night_sky", ["Background"]) is True
    assert mod.matches_attribute_groups("holding_cup", ["Background"]) is False

    # 4. Isolated HTTP session (never calls requests_cache.install_cache globally)
    with mod._build_session(use_cache=True) as sess:
        assert isinstance(sess, requests_cache.CachedSession)
    assert requests_cache.patcher.is_installed() is False

    # 5. Real sd-dynamic-prompts (priority 0) + Ranbooru (priority 50) coexistence
    DPLoader = _load_dynamic_prompts()
    dp_script = DPLoader()
    assert dp_script.sorting_priority < script.sorting_priority

    fake_posts = [
        {"id": idx, "tags": f"scene_{idx} chair long_hair blue_eyes cafe_{idx}"}
        for idx in range(1, 7)
    ]
    fake_session = _FakeSession(lambda url: fake_posts)
    orig_build_session = mod._build_session
    mod._build_session = lambda use_cache: fake_session
    try:
        p = types.SimpleNamespace(
            prompt="{day|night}, [ranbooru], masterpiece",
            negative_prompt="bad_hands",
            all_prompts=["{day|night}, [ranbooru], masterpiece"] * 4,
            all_negative_prompts=["bad_hands"] * 4,
            enable_hr=True,
            hr_prompt="{day|night}, [ranbooru], masterpiece",
            hr_negative_prompt="bad_hands",
            all_hr_prompts=["{day|night}, [ranbooru], masterpiece"] * 4,
            all_hr_negative_prompts=["bad_hands"] * 4,
            seed=100,
            subseed=200,
            all_seeds=[100, 101, 102, 103],
            all_subseeds=[200, 201, 202, 203],
            subseed_strength=0.0,
            batch_size=2,
            n_iter=2,
            width=512,
            height=512,
            steps=20,
            extra_generation_params={},
            disable_extra_networks=False,
        )
        dp_args = (
            True, False, 1, False, False, False, 1.1, 1.5, 50, 1.0,
            False, False, False, False, False, 0, None, None,
        )
        ran_args = _default_ranbooru_args(
            script,
            exclude_attributes=["Hair & Eyes"],
            use_same_seed=True,
            use_cache=False,
        )

        # Run in ScriptRunner sorting_priority order
        scripts_sorted = sorted([script, dp_script], key=lambda s: s.sorting_priority)
        assert scripts_sorted[0] is dp_script and scripts_sorted[1] is script
        dp_script.process(p, *dp_args)
        script.process(p, *ran_args)

        assert fake_session.closed is True
        assert len(p.all_prompts) == 4
        assert len(set(p.all_prompts)) == 4, f"Expected 4 distinct scenes, got {p.all_prompts}"
        for idx in range(4):
            pr = p.all_prompts[idx]
            assert pr.startswith("day, ") or pr.startswith("night, "), f"DP prefix missing: {pr}"
            assert pr.endswith(", masterpiece"), f"Trailing style missing: {pr}"
            assert "[ranbooru]" not in pr
            assert "long_hair" not in pr and "blue_eyes" not in pr
            assert "chair" in pr and "scene_" in pr
            assert p.all_hr_prompts[idx] == pr
        assert p.all_seeds == [100, 100, 100, 100]

        # 6. Negative and Chaos modes run cleanly without 1-arg get_prompt_lengths crash
        p_neg = types.SimpleNamespace(
            prompt="masterpiece, [ranbooru]",
            negative_prompt="bad_hands",
            all_prompts=["masterpiece, [ranbooru]"],
            all_negative_prompts=["bad_hands"],
            seed=42,
            all_seeds=[42],
            batch_size=1,
            n_iter=1,
        )
        script.process(
            p_neg,
            *_default_ranbooru_args(script, negative_mode="Negative", use_cache=False),
        )
        assert p_neg.all_prompts == ["masterpiece"]
        assert p_neg.all_negative_prompts[0].startswith("bad_hands, ")
        assert "scene_" in p_neg.all_negative_prompts[0]

        p_chaos = types.SimpleNamespace(
            prompt="masterpiece",
            negative_prompt="bad_hands",
            all_prompts=["masterpiece"],
            all_negative_prompts=["bad_hands"],
            seed=42,
            all_seeds=[42],
            batch_size=1,
            n_iter=1,
        )
        script.process(
            p_chaos,
            *_default_ranbooru_args(script, chaos_mode="Chaos", use_cache=False),
        )
        assert len(p_chaos.all_prompts) == 1 and len(p_chaos.all_negative_prompts) == 1
    finally:
        mod._build_session = orig_build_session

    # 7. Gradio 4 UI, parameter alignment, ratings list, and credential config hygiene
    rating_upd = mod.get_available_ratings("danbooru")
    assert isinstance(rating_upd["choices"], list)
    assert "Sensitive" in rating_upd["choices"]

    with gr.Blocks():
        controls = script.ui(False)

    proc_params = [k for k in inspect.signature(script.process).parameters if k not in ("self", "p")]
    post_params = [k for k in inspect.signature(script.postprocess).parameters if k not in ("self", "p", "processed")]
    assert len(controls) == len(proc_params) == len(post_params) == 48
    assert "before_process" not in mod.Script.__dict__

    # Last 3 returned controls are api_key, user_id, save_credentials
    for cred_ctrl in controls[-3:]:
        assert getattr(cred_ctrl, "do_not_save_to_config", False) is True

    with open(os.path.join(EXT_ROOT, "scripts", "ranbooru.py"), "r", encoding="utf-8") as f:
        src = f.read()
    assert "gr.Box" not in src
    assert "install_cache" not in src
    assert "get_prompt_lengths" not in src

    print("test_ranbooru_reforge: ALL PASSED")


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as user_tmp:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        run_checks(user_tmp)
    return 0


def test_ranbooru_reforge():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
