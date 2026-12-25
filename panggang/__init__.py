bl_info = {"name": "Panggang", "author": "fthn3d", "version": (1, 9, 0),
           "blender": (4, 2, 0), "category": "Material",
           "location": "3D View > N > Panggang",
           "description": "One click map baking with infinite dilation"}

import colorsys
import os
import re
import time
import bpy
import numpy as np

MAPS = ["BaseColor", "Emission", "AO", "ID", "Curvature", "Position",
        "Thickness", "Normal"]
COLOR_MAPS = {"BaseColor", "Emission", "ID"}
ATTR = "_panggang_bake"


def dilate(rgba, filled, steps=None):
    """Infinite dilation: grow the islands ring by ring until the image is full."""
    h, w = filled.shape
    done = np.pad(filled, 1, constant_values=True).ravel()
    pix = np.pad(rgba, ((1, 1), (1, 1), (0, 0))).reshape(-1, 4)
    W = w + 2
    cross, diag = (-1, 1, -W, W), (-W - 1, -W + 1, W - 1, W + 1)
    front = np.flatnonzero(np.pad(filled, 1).ravel())
    ring = 0
    while front.size and (steps is None or ring < steps):
        new = []
        for off in (cross + diag if ring % 2 else cross):
            target = front + off
            free = ~done[target]
            target = target[free]
            pix[target] = pix[front[free]]
            done[target] = True
            new.append(target)
        front = np.concatenate(new)
        ring += 1
    out = pix.reshape(h + 2, W, 4)[1:-1, 1:-1]
    out[..., 3] = done.reshape(h + 2, W)[1:-1, 1:-1]
    return out


def diffuse(rgba, filled):
    """Fill empty pixels with a soft blend of their surroundings (push-pull)."""
    h, w = filled.shape
    weight = filled.astype(np.float32)[..., None]
    color = rgba[..., :3] * weight
    if h > 1 or w > 1:
        c = np.pad(color, ((0, h % 2), (0, w % 2), (0, 0)))
        n = np.pad(weight, ((0, h % 2), (0, w % 2), (0, 0)))
        shape = (c.shape[0] // 2, 2, c.shape[1] // 2, 2, -1)
        c, n = c.reshape(shape).sum((1, 3)), n.reshape(shape).sum((1, 3))
        low = c / np.maximum(n, 1e-6)
        low = diffuse(low, n[..., 0] > 0)[..., :3]
        up = low.repeat(2, 0).repeat(2, 1)[:h, :w]
        color = np.where(filled[..., None], rgba[..., :3], up)
    out = np.ones((h, w, 4), np.float32)
    out[..., :3] = color
    return out


DEFAULT_BG = {"Normal": (0.5, 0.5, 1.0), "AO": (1.0, 1.0, 1.0), "Curvature": (0.5, 0.5, 0.5)}


def pad(px, mask, mode, width, kind=None):
    """Apply the chosen padding around the UV islands."""
    if mode == 'INFINITE':
        return dilate(px, mask)
    if mode == 'OFF':
        px[~mask] = 0
        return px
    out = dilate(px, mask, width)
    reached = out[..., 3] > 0.5
    if mode == 'DIFFUSION':
        return diffuse(out, reached)
    if mode == 'BACKGROUND':
        out[~reached] = (*DEFAULT_BG.get(kind, (0.0, 0.0, 0.0)), 1.0)
    return out


def dilate_image(img, mode, width):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    mask = px[..., 3] > 0.5
    if mask.any():
        img.pixels.foreach_set(pad(px, mask, mode, width).ravel())
        img.update()


def downsample(px, factor, srgb):
    """Box filter a supersampled bake, averaging covered subpixels only.

    Works in strips so the temporary arrays stay small at 4K and 8K."""
    h, w = px.shape[0] // factor, px.shape[1] // factor
    out = np.zeros((h, w, 4), np.float32)
    for y in range(0, h, 128):
        rows = min(128, h - y)
        blocks = px[y * factor:(y + rows) * factor].reshape(rows, factor, w, factor, 4)
        mask = (blocks[..., 3] > 0.5)[..., None]
        rgb = blocks[..., :3]
        if srgb:  # average in linear light
            rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        count = mask.sum((1, 3))
        rgb = (rgb * mask).sum((1, 3), dtype=np.float32) / np.maximum(count, 1)
        if srgb:
            rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
        out[y:y + rows, :, :3] = rgb
        out[y:y + rows, :, 3] = count[..., 0] > 0
    return out


def denoise(px, mask, radius, tolerance=0.2):
    """Edge preserving (bilateral) blur of a grey map, using baked pixels only."""
    h, w = mask.shape
    gray = px[..., 0].copy()
    values, valid = np.pad(gray, radius), np.pad(mask, radius)
    total, weight = np.zeros_like(gray), np.zeros_like(gray)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            view = slice(radius + dy, radius + dy + h), slice(radius + dx, radius + dx + w)
            other = values[view]
            near = np.exp(-2 * (dx * dx + dy * dy) / (radius * radius))
            k = np.exp(-((other - gray) / tolerance) ** 2) * valid[view] * np.float32(near)
            total += k * other
            weight += k
    px[..., :3] = np.where(mask, total / np.maximum(weight, 1e-6), gray)[..., None]


def process(px, factor, kind, padding, smooth=0):
    """Downsample, then dilate. Pure numpy, so it can run in a worker thread."""
    if factor > 1:
        px = downsample(px, factor, kind in COLOR_MAPS)
    mask = px[..., 3] > 0.5
    if kind == "Normal":
        v = px[..., :3] * 2 - 1
        v /= np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-6)
        px[..., :3] = v * 0.5 + 0.5
    if not mask.any():
        raise RuntimeError("no pixels were baked (check UVs and the console)")
    if kind == "AO" and smooth:
        denoise(px, mask, smooth)
    return pad(px, mask, *padding, kind)


def resolve(big, name, size, factor, kind, keep_old, padding, smooth=0):
    """Turn the baked temp image into the final one, reusing the old image if allowed."""
    n = size * factor
    px = np.empty(n * n * 4, np.float32)
    big.pixels.foreach_get(px)
    px = process(px.reshape(n, n, 4), factor, kind, padding, smooth)
    old = None if keep_old else bpy.data.images.get(name)
    img = old
    # write into the existing image when possible: nothing to delete or relink
    if img is None or not img.size[0] or img.channels != 4 or img.library:
        img = bpy.data.images.new(name, size, size, alpha=True, float_buffer=big.is_float)
    elif tuple(img.size) != (size, size):
        img.scale(size, size)
    img.colorspace_settings.name = 'sRGB' if kind in COLOR_MAPS else 'Non-Color'
    img.pixels.foreach_set(px.ravel())
    img.update()
    if old and old != img:  # unusable old image (e.g. missing file)
        old.user_remap(img)
        bpy.data.images.remove(old)
        img.name = name
    bpy.data.images.remove(big)
    return img


def run_bake(background, **settings):
    """Bake. In background mode, run as a Blender job and yield until it ends."""
    if not background:
        bpy.ops.object.bake(**settings)
        return True
    state = []

    def complete(*_):
        state.append(True)

    def cancelled(*_):
        state.append(False)
    handlers = bpy.app.handlers
    handlers.object_bake_complete.append(complete)
    handlers.object_bake_cancel.append(cancelled)
    try:
        if 'RUNNING_MODAL' not in bpy.ops.object.bake('INVOKE_DEFAULT', **settings):
            raise RuntimeError("Blender could not start the bake")
        idle = 0
        while bpy.app.is_job_running('OBJECT_BAKE') or (not state and idle < 20):
            idle += 1
            yield
        return state[0] if state else True
    finally:
        handlers.object_bake_complete.remove(complete)
        handlers.object_bake_cancel.remove(cancelled)


def bake_versions(name):
    """Images made by this add-on called `name`, `name.001`, and so on."""
    pattern = re.compile(re.escape(name) + r"(\.\d{3})?")
    return [i for i in bpy.data.images if not i.library and pattern.fullmatch(i.name)]


def replace_old(img, name):
    """Point every user of older bakes at `img`, delete them, take their name."""
    removed = 0
    for old in bake_versions(name):
        if old != img:
            old.user_remap(img)
            bpy.data.images.remove(old)
            removed += 1
    img.name = name
    return removed


def materials_of(objs):
    return {s.material for o in objs for s in o.material_slots if s.material}


def bakeable_objects(context, mats):
    """Visible, renderable meshes using any of the given materials."""
    return [o for o in context.view_layer.objects
            if o.type == 'MESH' and o.visible_get() and not o.hide_select
            and not o.hide_render and materials_of([o]) & mats]


def surface_color(mat, kind):
    """(source socket, constant colour) feeding the requested map."""
    nodes = mat.node_tree.nodes
    out = mat.node_tree.get_output_node('CYCLES') or mat.node_tree.get_output_node('ALL')
    link = out.inputs['Surface'].links if out else None
    node = link[0].from_node if link else None
    if node and node.type not in {'BSDF_PRINCIPLED', 'EMISSION'}:
        if link[0].from_socket.type != 'SHADER':  # colour wired into output
            return (link[0].from_socket, None) if kind == "BaseColor" else (None, (0, 0, 0, 1))
        node = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if node is None:
        raise RuntimeError(f"{mat.name}: no Principled/Emission/colour output")
    if kind == "BaseColor":
        sock = node.inputs['Base Color' if node.type == 'BSDF_PRINCIPLED' else 'Color']
    elif node.type == 'EMISSION':
        sock = node.inputs['Color']
    else:
        sock = node.inputs['Emission Color']
        if not sock.is_linked and node.inputs['Emission Strength'].default_value == 0:
            return None, (0, 0, 0, 1)
    if sock.is_linked:
        return sock.links[0].from_socket, None
    return None, tuple(sock.default_value)


def id_color(index):
    """Distinct linear colour number `index` (golden ratio hue steps)."""
    rgb = colorsys.hsv_to_rgb((index * 0.618034) % 1.0,
                              (0.85, 0.6, 0.95)[index % 3], (0.95, 0.8, 0.6)[index // 3 % 3])
    return [((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in rgb]


def paint_ids(objs, source):
    """Store the ID colour of every object as a temporary colour attribute."""
    part = 0
    for number, obj in enumerate(sorted(objs, key=lambda o: o.name)):
        me = obj.data
        domain = 'POINT'
        if source == 'VERTEX':
            attr = me.color_attributes.active_color
            if attr is None:
                raise RuntimeError(f"{obj.name}: no vertex color")
            domain = attr.domain
            col = np.empty(len(attr.data) * 4, np.float32)
            attr.data.foreach_get("color", col)
        else:
            n = len(me.vertices)
            col = np.ones((n, 4), np.float32)
            if source == 'MESH':
                col[:, :3] = id_color(number)
            else:  # loose parts
                root = list(range(n))

                def find(i):
                    while root[i] != i:
                        root[i] = root[root[i]]
                        i = root[i]
                    return i
                for e in me.edges:
                    i, j = e.vertices
                    root[find(i)] = find(j)
                colors = {}
                for i in range(n):
                    r = find(i)
                    if r not in colors:
                        colors[r] = id_color(part)
                        part += 1
                    col[i, :3] = colors[r]
        if ATTR in me.attributes:
            me.attributes.remove(me.attributes[ATTR])
        me.attributes.new(ATTR, 'FLOAT_COLOR', domain).data.foreach_set("color", col.ravel())


def add_temp_materials(objs):
    """Give bare high poly meshes a material; return a function that undoes it."""
    if all(o.material_slots and all(s.material for s in o.material_slots) for o in objs):
        return None, lambda: None
    temp = bpy.data.materials.new("_panggang_temp")
    temp.use_nodes = True
    appended, filled = [], []
    for o in objs:
        if not o.material_slots:
            o.data.materials.append(temp)
            appended.append(o.data)
        for slot in o.material_slots:
            if not slot.material:
                slot.material = temp
                filled.append(slot)

    def restore():
        for slot in filled:
            slot.material = None
        for me in appended:
            me.materials.pop()
        bpy.data.materials.remove(temp)
    return temp, restore


def override_surface(mat, kind, opts):
    """Make a source material emit the map; return a function that restores it."""
    if kind == "Normal" or (kind == "AO" and not opts["ao_self"]):
        return lambda: None
    tree = mat.node_tree
    nodes, links = tree.nodes, tree.links
    made = []

    def new(name, **attrs):
        node = nodes.new(name)
        for key, val in attrs.items():
            setattr(node, key, val)
        made.append(node)
        return node

    def math(op, a, b, clamp=False):
        node = new('ShaderNodeMath', operation=op, use_clamp=clamp)
        for socket, val in zip(node.inputs, (a, b)):
            if isinstance(val, (int, float)):
                socket.default_value = val
            else:
                links.new(val, socket)
        return node.outputs[0]

    out = tree.get_output_node('CYCLES') or tree.get_output_node('ALL')
    source, value, old = None, None, None
    if kind in {"BaseColor", "Emission"}:
        source, value = surface_color(mat, kind)
    elif kind == "ID" and opts["id_source"] == 'MATERIAL':
        value = (*id_color(opts["materials"].index(mat.name)), 1)
    elif kind == "ID":
        source = new('ShaderNodeAttribute', attribute_name=ATTR).outputs['Color']
    elif kind == "Position":
        geo = new('ShaderNodeNewGeometry')
        sub = new('ShaderNodeVectorMath', operation='SUBTRACT')
        div = new('ShaderNodeVectorMath', operation='DIVIDE')
        links.new(geo.outputs['Position'], sub.inputs[0])
        sub.inputs[1].default_value = opts["bounds"][0]
        links.new(sub.outputs[0], div.inputs[0])
        div.inputs[1].default_value = opts["bounds"][1]
        source = div.outputs[0]
    elif kind == "Curvature":
        # occlusion outside = cavity, occlusion inside = edge; flat stays 0.5
        sides = []
        for inside in (False, True):
            ao = new('ShaderNodeAmbientOcclusion', inside=inside, only_local=True)
            ao.inputs['Distance'].default_value = opts["radius"]
            ao.samples = 1
            sides.append(ao.outputs['AO'])
        diff = math('SUBTRACT', sides[0], sides[1])
        source = math('ADD', math('MULTIPLY', diff, opts["contrast"]), 0.5, clamp=True)
    elif kind == "AO":
        ao = new('ShaderNodeAmbientOcclusion', only_local=True)
        ao.samples = 1  # rays per render sample; the Samples setting does the rest
        world = bpy.context.scene.world
        ao.inputs['Distance'].default_value = world.light_settings.distance if world else 10
        source = ao.outputs['AO']
    else:  # Thickness: occlusion measured inside the mesh
        ao = new('ShaderNodeAmbientOcclusion', inside=True, only_local=True)
        ao.samples = 1
        source = math('SUBTRACT', 1.0, ao.outputs['AO'])
    emit = new('ShaderNodeEmission')
    if source:
        links.new(source, emit.inputs['Color'])
    else:
        emit.inputs['Color'].default_value = value
    if out is None:
        out = new('ShaderNodeOutputMaterial')
    elif out.inputs['Surface'].is_linked:
        old = out.inputs['Surface'].links[0].from_socket
    links.new(emit.outputs[0], out.inputs['Surface'])

    def restore():
        for node in made:
            nodes.remove(node)
        if old:
            links.new(old, out.inputs['Surface'])
    return restore


def add_target(mat, image):
    """Active image node that receives the bake; return a function that removes it."""
    nodes = mat.node_tree.nodes
    old_active = nodes.active
    tex = nodes.new('ShaderNodeTexImage')
    tex.image = image
    nodes.active = tex

    def restore():
        nodes.remove(tex)
        nodes.active = old_active
    return restore


def save_image(img, props):
    folder = bpy.path.abspath(props.folder)
    os.makedirs(folder, exist_ok=True)
    base = bpy.path.clean_name(re.sub(r"\.\d{3}$", "", img.name))
    path, i = os.path.join(folder, base + ".png"), 1
    while props.keep_old and os.path.exists(path):
        path = os.path.join(folder, f"{base}_{i:03}.png")
        i += 1
    img.filepath_raw, img.file_format = path, 'PNG'
    img.save()


class F3D_Props(bpy.types.PropertyGroup):
    maps: bpy.props.EnumProperty(
        name="Maps", description="Maps to bake (Shift+click for several)", options={'ENUM_FLAG'},
        items=[(m, m, f"Bake the {m} map") for m in MAPS], default={"BaseColor"})
    scope: bpy.props.EnumProperty(name="Bake", default='MATERIAL', items=[
        ('SELECTED', "Selected", "Bake every material on the selected objects"),
        ('MATERIAL', "Per Material", "Bake by material, no need to select objects")])
    material: bpy.props.PointerProperty(
        name="Material", type=bpy.types.Material,
        description="Material to bake. Empty = all materials on visible objects")
    size: bpy.props.EnumProperty(name="Size", description="Texture resolution in pixels", default='2048',
                                 items=[(s, s, f"{s} x {s} pixels") for s in ('512', '1024', '2048', '4096')])
    samples: bpy.props.IntProperty(name="Samples (AO/Curvature/Thickness)", default=512, min=1, max=4096,
                                   description="Higher is cleaner but slower")
    aa: bpy.props.EnumProperty(name="Anti-aliasing", default='1',
                                description="Bake larger, then scale down", items=[
        ('1', "Off", "Fastest, jagged edges"), ('2', "2x", "Supersampling 2x2"), ('4', "4x", "Supersampling 4x4")])
    ao_self: bpy.props.BoolProperty(
        name="AO: Same Object Only", default=True,
        description="Other objects don't cast AO onto this one")
    ao_denoise: bpy.props.IntProperty(
        name="AO Denoise (px)", default=4, min=0, max=16,
        description="Smooth AO noise after baking. 0 = off")
    id_source: bpy.props.EnumProperty(name="ID Source", default='MATERIAL',
                                       description="What gets its own ID colour", items=[
        ('MATERIAL', "Material", "One colour per material"),
        ('VERTEX', "Vertex Color", "Active colour attribute"),
        ('MESH', "Mesh / Object", "One colour per object"),
        ('PARTS', "Loose Parts", "One colour per disconnected piece")])
    radius: bpy.props.FloatProperty(
        name="Curvature Radius %", default=0.5, min=0.01, max=10,
        description="Edge width, in percent of the model diagonal")
    contrast: bpy.props.FloatProperty(name="Curvature Contrast", default=1.0, min=0.1, max=10,
                                    description="Strength of edges and cavities")
    ray_distance: bpy.props.FloatProperty(
        name="Max Ray Distance", default=0.0, min=0, unit='LENGTH', description="0 = unlimited")
    padding: bpy.props.EnumProperty(
        name="Padding", description="How to fill the area outside the UV islands",
        default='INFINITE', items=[
            ('INFINITE', "Dilation Infinite", "Extend edge pixels until the image is full"),
            ('DIFFUSION', "Dilation + Diffusion", "Dilate, then blend softly into the rest"),
            ('TRANSPARENT', "Dilation + Transparent", "Dilate, leave the rest transparent"),
            ('BACKGROUND', "Dilation + Default Color", "Dilate, fill the rest with the map's neutral color"),
            ('OFF', "Off", "No padding, transparent outside the UV islands")])
    padding_px: bpy.props.IntProperty(
        name="Dilation (px)", default=16, min=1, max=512,
        description="Padding width in pixels of the final texture")
    status: bpy.props.StringProperty(options={'SKIP_SAVE'})
    results: bpy.props.StringProperty(options={'SKIP_SAVE'})
    timing: bpy.props.StringProperty(options={'SKIP_SAVE'})
    gpu: bpy.props.BoolProperty(name="Use GPU", default=True,
                               description="Bake on the GPU set in Preferences > System")
    high_to_low: bpy.props.BoolProperty(name="High to Low (selected to active)",
        description="Bake the selected high poly onto the active low poly")
    extrusion: bpy.props.FloatProperty(name="Extrusion", default=0.02, min=0, unit='LENGTH',
                                       description="How far rays start outside the low poly")
    folder: bpy.props.StringProperty(name="Output Folder", default="//textures", subtype='DIR_PATH',
                                     description="Where PNG files are saved")
    auto_save: bpy.props.BoolProperty(name="Auto Save", default=False,
                                    description="Save a PNG right after each bake")
    fake_user: bpy.props.BoolProperty(name="Fake User", default=False,
        description="Keep unused baked images in the .blend. Off: they are dropped on reload")
    keep_old: bpy.props.BoolProperty(name="Don't Overwrite", default=True,
        description="On: keep old images and files. Off: replace them, in Blender and on disk")


def can_save(op, props):
    if props.folder.startswith("//") and not bpy.data.filepath:
        op.report({'ERROR'}, "Save the .blend first or choose a folder")
        return False
    return True


class F3D_OT_bake(bpy.types.Operator):
    bl_idname = "panggang.bake"
    bl_label = "Bake"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = "Bake the chosen maps in the background. Esc cancels"

    running = False
    stop = False
    message = ""
    factor = 0.0

    @classmethod
    def poll(cls, context):
        return not cls.running and not bpy.app.is_job_running('OBJECT_BAKE')

    def execute(self, context):  # scripts: run everything at once
        F3D_OT_bake.stop = False
        gen = self._run(context, background=False)
        while True:
            try:
                next(gen)
            except StopIteration as done:
                return done.value

    def invoke(self, context, _event):  # button: keep Blender responsive
        F3D_OT_bake.running, F3D_OT_bake.stop = True, False
        F3D_OT_bake.message, F3D_OT_bake.factor = "Preparing...", 0.0
        self._gen = self._run(context, background=True)
        self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _stop(self, context):
        F3D_OT_bake.running = False
        context.window_manager.event_timer_remove(self._timer)
        context.workspace.status_text_set(None)
        self._redraw(context)

    def _redraw(self, context):
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                area.tag_redraw()

    def cancel(self, context):
        self._gen.close()
        self._stop(context)

    def modal(self, context, event):
        if event.type == 'ESC':
            F3D_OT_bake.stop = True
            return {'PASS_THROUGH'}  # Blender's bake job also needs it
        # undo, save, open and edit mode would break the temporary bake setup
        if event.type == 'TAB' or ((event.ctrl or event.oskey) and event.type in {'Z', 'S', 'O', 'N'}):
            return {'RUNNING_MODAL'}
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        try:
            next(self._gen)
        except StopIteration as done:
            self._stop(context)
            return done.value
        except Exception:
            self._stop(context)
            raise
        context.workspace.status_text_set(f"Panggang: {F3D_OT_bake.message}  (Esc cancels)")
        self._redraw(context)
        return {'PASS_THROUGH'}

    def _run(self, context, background):
        p = context.scene.panggang
        if context.mode != 'OBJECT':
            self.report({'ERROR'}, "Switch to Object Mode first")
            return {'CANCELLED'}
        if p.auto_save and not can_save(self, p):
            return {'CANCELLED'}
        by_material = p.scope == 'MATERIAL'
        h2l = p.high_to_low and not by_material
        active = context.active_object
        if by_material:
            wanted = {p.material} if p.material else materials_of(
                o for o in context.view_layer.objects if o.type == 'MESH')
            objs = bakeable_objects(context, wanted)
            if not p.material:  # skip what cannot be baked instead of failing
                skipped = [o.name for o in objs if not o.data.uv_layers]
                if skipped:
                    self.report({'WARNING'}, f"Skipped (no UV): {', '.join(skipped)}")
                objs = [o for o in objs if o.data.uv_layers]
        else:
            objs = [o for o in context.selected_objects if o.type == 'MESH']
        if not objs:
            self.report({'ERROR'}, "No visible mesh uses this material" if by_material
                        else "Select mesh objects")
            return {'CANCELLED'}
        if h2l and (active not in objs or len(objs) < 2):
            self.report({'ERROR'}, "High to low: select the high poly, then the low poly (active)")
            return {'CANCELLED'}
        targets = [active] if h2l else objs
        sources = [o for o in objs if o != active] if h2l else objs
        for o in targets:
            if not o.data.uv_layers:
                self.report({'ERROR'}, f"{o.name}: needs a UV map")
                return {'CANCELLED'}
            if not by_material and (not o.material_slots or any(
                    not s.material for s in o.material_slots)):
                self.report({'ERROR'}, f"{o.name}: needs a material in every slot")
                return {'CANCELLED'}
        mats = materials_of(targets)
        if by_material:
            mats &= wanted
        return (yield from self._bake(context, p, objs, targets, sources, mats,
                                      by_material, h2l, background))

    def _bake(self, context, p, objs, targets, sources, mats,
              by_material, h2l, background):
        scene = context.scene
        corners = []
        for o in objs:
            m = np.array(o.matrix_world)
            corners += [m[:3, :3] @ np.array(c) + m[:3, 3] for c in o.bound_box]
        corners = np.array(corners)
        low = corners.min(0)
        span = np.maximum(corners.max(0) - low, 1e-6)
        size = int(p.size)
        factor = min(int(p.aa), max(8192 // size, 1))  # 8K is the render limit
        if factor < int(p.aa):
            self.report({'WARNING'}, f"Anti-aliasing limited to {factor}x at {size}px")

        old_engine = scene.render.engine
        scene.render.engine = 'CYCLES'
        old = (scene.cycles.samples, scene.cycles.device)
        scene.cycles.device = 'GPU' if p.gpu else 'CPU'
        cycles = context.preferences.addons.get('cycles')
        if p.gpu and cycles and cycles.preferences.compute_device_type == 'NONE':
            self.report({'WARNING'}, "No GPU enabled in Preferences > System, baking on CPU")
        old_persistent = scene.render.use_persistent_data
        scene.render.use_persistent_data = True  # keep scene data between maps
        done, failed = [], []
        layer = context.view_layer
        old_active = layer.objects.active
        old_selected = [o for o in layer.objects if o.select_get()]
        maps = [m for m in MAPS if m in p.maps]
        keep_old, replaced = p.keep_old, 0
        started, times = time.time(), []
        try:
            if by_material:  # the bake operator works on the selection
                for o in old_selected:
                    o.select_set(False)
                for o in objs:
                    o.select_set(True)
                layer.objects.active = objs[0]
            for step, kind in enumerate(maps):
                if F3D_OT_bake.stop:
                    break
                F3D_OT_bake.message = f"Baking {kind} ({step + 1}/{len(maps)})"
                F3D_OT_bake.factor = step / len(maps)
                if background:
                    yield  # show the message before the scene sync starts
                t0 = time.time()
                images, restores = {}, []
                try:
                    temp, undo = add_temp_materials(objs if by_material else sources)
                    restores.append(undo)
                    source_mats = materials_of(sources)
                    others = materials_of(targets) - mats  # not asked for
                    for m in mats | source_mats | others:
                        m.use_nodes = True
                    opts = {"id_source": p.id_source, "ao_self": p.ao_self, "contrast": p.contrast,
                            "materials": sorted(m.name for m in bpy.data.materials if m != temp),
                            "bounds": (tuple(low), tuple(span)),
                            "radius": float(np.linalg.norm(span)) * p.radius / 100}
                    if kind == "ID" and p.id_source != 'MATERIAL':
                        paint_ids(sources, p.id_source)
                    for mat in (source_mats if h2l else mats):
                        restores.append(override_surface(mat, kind, opts))
                    for mat in mats:
                        flt = kind not in COLOR_MAPS
                        img = bpy.data.images.new(f"_panggang_tmp_{mat.name}_{kind}", size * factor,
                                                  size * factor, alpha=True, float_buffer=flt)
                        if flt:
                            img.colorspace_settings.name = 'Non-Color'
                        img.generated_color = (0, 0, 0, 0)
                        images[mat] = img
                        restores.append(add_target(mat, img))
                    if others:  # their slots still need somewhere to bake to
                        dummy = bpy.data.images.new("_panggang_dummy", 8, 8)
                        restores.append(lambda d=dummy: bpy.data.images.remove(d))
                        for mat in others:
                            restores.append(add_target(mat, dummy))
                    scene.cycles.samples = (
                        p.samples if kind in {"AO", "Thickness", "Curvature"} else 1)
                    finished = yield from run_bake(
                        background, type='NORMAL' if kind == "Normal"
                        else 'AO' if kind == "AO" and not p.ao_self else 'EMIT',
                        margin=0, use_clear=False, target='IMAGE_TEXTURES',
                        use_selected_to_active=h2l,
                        cage_extrusion=p.extrusion if h2l else 0.0,
                        max_ray_distance=p.ray_distance if h2l else 0.0)
                    for restore in reversed(restores):
                        restore()
                    restores = []
                    if not finished:
                        F3D_OT_bake.stop = True
                    if F3D_OT_bake.stop:
                        for img in images.values():
                            bpy.data.images.remove(img)
                        break
                    F3D_OT_bake.message = f"Processing {kind}"
                    if background:
                        yield  # redraw once before the short processing pause
                    for mat, big in list(images.items()):
                        name = f"{mat.name}_{kind}"
                        replaced += bool(not keep_old and bpy.data.images.get(name))
                        img = resolve(big, name, size, factor, kind, keep_old,
                                      (p.padding, p.padding_px), p.ao_denoise)
                        del images[mat]
                        img.use_fake_user = p.fake_user
                        img["f3d"] = True
                        img["f3d_time"] = time.time()
                        img.pack()
                        if p.auto_save:
                            save_image(img, p)
                        done.append(img)
                except (RuntimeError, OSError, MemoryError) as exc:
                    failed.append(f"{kind}: {exc}")
                    for img in images.values():
                        if img in bpy.data.images.values():
                            bpy.data.images.remove(img)
                finally:
                    for restore in reversed(restores):
                        restore()
                    for o in sources:
                        if ATTR in o.data.attributes:
                            o.data.attributes.remove(o.data.attributes[ATTR])
                times.append(f"{kind} {time.time() - t0:.1f}s")
        finally:
            scene.cycles.samples, scene.cycles.device = old
            scene.render.use_persistent_data = old_persistent
            scene.render.engine = old_engine
            if by_material:
                for o in objs:
                    o.select_set(False)
                for o in old_selected:
                    o.select_set(True)
                layer.objects.active = old_active
        if done and context.screen:
            for area in context.screen.areas:
                if area.type == 'IMAGE_EDITOR':
                    area.spaces.active.image = done[0]
                    break
        names = [img.name for img in done]
        p.results = "\n".join(names)
        word = "Cancelled after" if F3D_OT_bake.stop else "Done in"
        p.status = f"{word} {time.time() - started:.1f}s"
        p.timing = ", ".join(times)
        if names:
            extra = f" (replaced {replaced} old)" if replaced else ""
            self.report({'INFO'}, f"Baked: {', '.join(names)}{extra}")
        if failed:
            p.status = "Finished with errors, " + p.status.lower()
            self.report({'ERROR'}, " | ".join(failed))
        return {'FINISHED'} if done else {'CANCELLED'}


class F3D_OT_show(bpy.types.Operator):
    bl_idname = "panggang.show_image"
    bl_label = "Show Image"
    bl_description = "Open this baked image in the Image Editor"

    name: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        img = bpy.data.images.get(self.name)
        area = next((a for a in context.screen.areas if a.type == 'IMAGE_EDITOR'), None)
        if not img or not area:
            self.report({'ERROR'}, "Image was removed" if not img else "Open an Image Editor first")
            return {'CANCELLED'}
        area.spaces.active.image = img
        return {'FINISHED'}


class F3D_OT_cleanup(bpy.types.Operator):
    bl_idname = "panggang.cleanup"
    bl_label = "Clean Up Old Bakes"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("Keep only the newest bake of each map, delete older .001 copies "
                      "from the .blend and move their users to the newest. Files on disk stay")

    @classmethod
    def poll(cls, context):
        return not F3D_OT_bake.running

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        def age(img):
            suffix = re.search(r"\.(\d{3})$", img.name)
            return img.get("f3d_time", 0.0), int(suffix[1]) if suffix else 0

        ours = {f"{m.name}_{k}" for m in bpy.data.materials for k in MAPS}
        names = {re.sub(r"\.\d{3}$", "", i.name) for i in bpy.data.images}
        names = {n for n in names if n in ours and bake_versions(n)}
        removed = sum(replace_old(max(bake_versions(n), key=age), n) for n in names)
        context.scene.panggang.results = "\n".join(sorted(names))
        self.report({'INFO'}, f"Removed {removed} old image(s)")
        return {'FINISHED'}


def unused_bakes():
    """Baked images that nothing uses. Fake users and open editors don't count."""
    baked = [i for i in bpy.data.images if i.get("f3d") and not i.library]
    if not baked:
        return []
    users = bpy.data.user_map(subset=baked)
    ui = (bpy.types.Screen, bpy.types.WorkSpace, bpy.types.WindowManager)
    return [i for i in baked if all(isinstance(u, ui) for u in users[i])]


class F3D_OT_delete_unused(bpy.types.Operator):
    bl_idname = "panggang.delete_unused"
    bl_label = "Delete Unused Bakes"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("Delete every baked image that no material or object uses, "
                      "including the newest and fake user ones. Files on disk stay")

    @classmethod
    def poll(cls, context):
        return not F3D_OT_bake.running

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        imgs = unused_bakes()
        for img in imgs:
            bpy.data.images.remove(img)
        p = context.scene.panggang
        p.results = "\n".join(n for n in p.results.split("\n") if n in bpy.data.images)
        self.report({'INFO'}, f"Deleted {len(imgs)} unused image(s)")
        return {'FINISHED'}


class F3D_OT_save(bpy.types.Operator):
    bl_idname = "panggang.save_bakes"
    bl_label = "Save All Bakes"
    bl_description = "Save every baked image as PNG in the output folder"

    def execute(self, context):
        p = context.scene.panggang
        if not can_save(self, p):
            return {'CANCELLED'}
        imgs = [i for i in bpy.data.images if i.get("f3d")]
        for img in imgs:
            save_image(img, p)
        self.report({'INFO'}, f"Saved {len(imgs)} image(s)")
        return {'FINISHED'}


class F3D_OT_dilate(bpy.types.Operator):
    bl_idname = "panggang.dilate"
    bl_label = "Pad Open Image"
    bl_description = "Apply the Padding setting to the Image Editor image (needs transparent background)"

    def execute(self, context):
        img = next((a.spaces.active.image for a in context.screen.areas
                    if a.type == 'IMAGE_EDITOR' and a.spaces.active.image), None)
        if img is None or img.channels != 4 or not img.size[0]:
            self.report({'ERROR'}, "Open an RGBA image in an Image Editor")
            return {'CANCELLED'}
        p = context.scene.panggang
        dilate_image(img, p.padding, p.padding_px)
        return {'FINISHED'}


class F3D_PT_panel(bpy.types.Panel):
    bl_label = "Panggang"
    bl_idname = "VIEW3D_PT_panggang"
    bl_space_type, bl_region_type, bl_category = 'VIEW_3D', 'UI', "Panggang"

    def draw(self, context):
        p, layout = context.scene.panggang, self.layout
        layout.row().prop(p, "scope", expand=True)
        by_material = p.scope == 'MATERIAL'
        if by_material:
            layout.prop(p, "material")
            if not p.material:
                layout.label(text="Empty = all materials", icon='INFO')
        layout.grid_flow(columns=2, align=True).prop(p, "maps")
        layout.prop(p, "size")
        layout.prop(p, "aa")
        layout.prop(p, "padding")
        if p.padding not in {'INFINITE', 'OFF'}:
            layout.prop(p, "padding_px")
        layout.prop(p, "samples")
        layout.prop(p, "gpu")
        if "AO" in p.maps:
            layout.prop(p, "ao_self")
            layout.prop(p, "ao_denoise")
        if "ID" in p.maps:
            layout.prop(p, "id_source")
        if "Curvature" in p.maps:
            layout.prop(p, "radius")
            layout.prop(p, "contrast")
        if not by_material:
            layout.prop(p, "high_to_low")
        if p.high_to_low and not by_material:
            layout.prop(p, "extrusion")
            layout.prop(p, "ray_distance")
        row = layout.row()
        row.scale_y = 1.6
        row.operator("panggang.bake", icon='RENDER_STILL')
        if F3D_OT_bake.running:
            layout.progress(factor=F3D_OT_bake.factor, text=F3D_OT_bake.message)
        elif p.status:
            info = layout.box().column(align=True)
            info.label(text=p.status, icon='TIME')
            for part in filter(None, p.timing.split(", ")):
                info.label(text=part)
            if p.results:
                col = layout.box().column(align=True)
                col.label(text="Baked images (click to open):")
                for name in p.results.split("\n"):
                    col.operator("panggang.show_image", text=name, icon='IMAGE_DATA').name = name
        box = layout.box()
        box.prop(p, "folder")
        box.prop(p, "auto_save")
        box.prop(p, "keep_old")
        box.prop(p, "fake_user")
        if not (p.fake_user or p.auto_save):
            box.label(text="Unused bakes are lost on reload", icon='ERROR')
        box.operator("panggang.save_bakes", icon='FILE_TICK')
        box.operator("panggang.cleanup", icon='TRASH')
        box.operator("panggang.delete_unused", icon='TRASH')
        layout.operator("panggang.dilate")


classes = (F3D_Props, F3D_OT_bake, F3D_OT_save, F3D_OT_dilate, F3D_OT_show,
           F3D_OT_cleanup, F3D_OT_delete_unused, F3D_PT_panel)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.panggang = bpy.props.PointerProperty(type=F3D_Props)


def unregister():
    del bpy.types.Scene.panggang
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
