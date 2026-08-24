import os
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

# Add project root to path
project_root = Path(__file__).parent.resolve()
sys.path.insert(0, str(project_root))

from utils.depth_estimator import estimate_depth
from utils.lighting_utils import (
    apply_tunnel_lighting, apply_area_spotlight, apply_cone_spotlight, apply_zone_lighting
)


def save_pil_image(image: Image.Image) -> str:
    output_dir = project_root / "outputs" / "temp"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = int(time.time() * 1000)
    output_path = output_dir / f"{timestamp}_gradio.png"
    image.save(output_path)
    return str(output_path)


def ui_relight(image, mode,
               tunnel_td, tunnel_int, tunnel_bw, tunnel_bs, tunnel_amb,
               area_x, area_y, area_dp, area_sp, area_dt, area_eb, area_int, area_bgi, area_fo,
               cone_tx, cone_ty, cone_tz, cone_lx, cone_ly, cone_lz, cone_ang, cone_int, cone_bgi, cone_fo,
               zone_c, zone_bw, zone_cb, zone_fb, zone_nb):
    if image is None:
        raise gr.Error("Please upload an image first!")

    gr.Info("Calculating depth map (might take a moment)...")
    image_path = save_pil_image(image)
    try:
        depth_map = estimate_depth(image_path, use_cache=True)
    except Exception as e:
        raise gr.Error(f"Error getting depth map: {str(e)}")

    img_array = np.array(image.convert("RGB"))
    gr.Info("Applying lighting effect...")

    try:
        if mode == "Tunnel Lighting":
            out_img = apply_tunnel_lighting(img_array, depth_map, tunnel_td, tunnel_int, tunnel_bw, tunnel_bs, tunnel_amb)
        elif mode == "Area Spotlighting":
            out_img = apply_area_spotlight(img_array, depth_map, area_x, area_y, area_dp, area_sp, area_dt, area_eb, area_int, area_bgi, area_fo)
        elif mode == "Cone Spotlight (3D)":
            out_img = apply_cone_spotlight(img_array, depth_map, cone_tx, cone_ty, cone_tz, cone_lx, cone_ly, cone_lz, cone_ang, cone_int, cone_bgi, cone_fo)
        elif mode == "Zone Lighting":
            out_img = apply_zone_lighting(img_array, depth_map, zone_c, zone_bw, center_brightness=zone_cb, far_brightness=zone_fb, near_brightness=zone_nb)
        else:
            out_img = img_array

        return Image.fromarray(out_img)
    except Exception as e:
        raise gr.Error(f"Error applying lighting: {str(e)}")


css = '''
.gradio-container {
    max-width: 900px !important;
    margin: 0 auto;
}
'''

with gr.Blocks(css=css, title="Depth-Aware Relighting Demo") as demo:
    gr.Markdown('''# Depth-Aware Relighting Demo
    Apply depth-aware lighting effects powered by Depth-Anything V2.
    ''')

    with gr.Row():
        with gr.Column():
            image_input_rl = gr.Image(label="Upload Image", type="pil")
            mode_rl = gr.Dropdown(
                label="Lighting Mode",
                choices=["Tunnel Lighting", "Area Spotlighting", "Cone Spotlight (3D)", "Zone Lighting"],
                value="Tunnel Lighting"
            )

            with gr.Group() as g_tunnel:
                tunnel_td = gr.Slider(0.0, 1.0, value=0.5, label="Target Depth")
                tunnel_int = gr.Slider(0.0, 2.0, value=1.0, label="Intensity")
                tunnel_bw = gr.Slider(0.05, 0.5, value=0.2, label="Beam Width")
                tunnel_bs = gr.Slider(1.0, 20.0, value=5.0, label="Beam Softness")
                tunnel_amb = gr.Slider(0.0, 1.0, value=0.2, label="Ambient Light")

            with gr.Group(visible=False) as g_area:
                area_x = gr.Slider(0.0, 1.0, value=0.5, label="X Position")
                area_y = gr.Slider(0.0, 1.0, value=0.5, label="Y Position")
                area_dp = gr.Slider(0.0, 1.0, value=0.5, label="Depth Position")
                area_sp = gr.Slider(0.1, 1.0, value=0.4, label="Spread")
                area_dt = gr.Slider(0.05, 0.6, value=0.25, label="Depth Tolerance")
                area_eb = gr.Slider(0.1, 1.5, value=0.8, label="Edge Blur")
                area_int = gr.Slider(0.5, 5.0, value=2.0, label="Intensity")
                area_bgi = gr.Slider(0.0, 1.0, value=0.3, label="Background Intensity")
                area_fo = gr.Slider(0.3, 3.0, value=1.5, label="Falloff")

            with gr.Group(visible=False) as g_cone:
                cone_tx = gr.Slider(0.0, 1.0, value=0.5, label="Target X")
                cone_ty = gr.Slider(0.0, 1.0, value=0.5, label="Target Y")
                cone_tz = gr.Slider(0.0, 1.0, value=0.5, label="Target Z")
                cone_lx = gr.Slider(-100, 200, value=0, label="Light X Offset")
                cone_ly = gr.Slider(-100, 200, value=0, label="Light Y Offset")
                cone_lz = gr.Slider(-100, 200, value=100, label="Light Z Offset")
                cone_ang = gr.Slider(10, 100, value=30, label="Cone Angle (deg)")
                cone_int = gr.Slider(0.0, 10.0, value=1.5, label="Intensity")
                cone_bgi = gr.Slider(0.0, 1.0, value=0.2, label="Background Intensity")
                cone_fo = gr.Slider(0.1, 5.0, value=1.0, label="Falloff")

            with gr.Group(visible=False) as g_zone:
                zone_c = gr.Slider(0.0, 1.0, value=0.5, label="Zone Center Depth")
                zone_bw = gr.Slider(0.05, 0.8, value=0.3, label="Bandwidth")
                zone_cb = gr.Slider(-1.0, 1.0, value=0.5, label="Center Brightness")
                zone_fb = gr.Slider(-1.0, 1.0, value=-0.5, label="Far Brightness")
                zone_nb = gr.Slider(-1.0, 1.0, value=-0.5, label="Near Brightness")

            def update_visibility(mode):
                return [
                    gr.update(visible=mode == "Tunnel Lighting"),
                    gr.update(visible=mode == "Area Spotlighting"),
                    gr.update(visible=mode == "Cone Spotlight (3D)"),
                    gr.update(visible=mode == "Zone Lighting")
                ]

            mode_rl.change(
                update_visibility,
                inputs=mode_rl,
                outputs=[g_tunnel, g_area, g_cone, g_zone]
            )

            btn_relight = gr.Button("Apply Relighting", variant="primary")

        with gr.Column():
            result_image_rl = gr.Image(label="Relit Result", interactive=False)

    btn_relight.click(
        fn=ui_relight,
        inputs=[
            image_input_rl, mode_rl,
            tunnel_td, tunnel_int, tunnel_bw, tunnel_bs, tunnel_amb,
            area_x, area_y, area_dp, area_sp, area_dt, area_eb, area_int, area_bgi, area_fo,
            cone_tx, cone_ty, cone_tz, cone_lx, cone_ly, cone_lz, cone_ang, cone_int, cone_bgi, cone_fo,
            zone_c, zone_bw, zone_cb, zone_fb, zone_nb
        ],
        outputs=[result_image_rl]
    )

if __name__ == "__main__":
    demo.launch(share=True)
