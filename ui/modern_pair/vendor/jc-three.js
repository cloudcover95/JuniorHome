/* SPDX-License-Identifier: MIT
 * JuniorCloud local THREE replacement (authored in-tree, no download).
 * Implements the subset used by cloudcover95 modules (Scene,
 * PerspectiveCamera, geometries, Mesh/Points/InstancedMesh, materials,
 * Raycaster) rendering projected points/wireframe on Canvas2D.
 * NOT three.js: no WebGL/GPU, ShaderMaterial GLSL is not executed.
 * Raycast picking is real ray-vs-bounding-sphere (per instance for
 * InstancedMesh, params.*.threshold widens the sphere), sorted by
 * distance with instanceId -- coarser than triangle picking, labelled.
 * window.JC_THREE_LOCAL says so.
 */
(function (w) {
  "use strict";
  w.JC_THREE_LOCAL = { local: true, renderer: "canvas2d", webgl: false,
    shader_glsl_executed: false, raycast_picking: "bounding-sphere" };
  function V3(x, y, z) { this.x = x || 0; this.y = y || 0; this.z = z || 0; }
  V3.prototype.set = function (x, y, z) { this.x = x; this.y = y; this.z = z; return this; };
  V3.prototype.copy = function (v) { this.x = v.x; this.y = v.y; this.z = v.z; return this; };
  V3.prototype.clone = function () { return new V3(this.x, this.y, this.z); };
  V3.prototype.add = function (v) { this.x += v.x; this.y += v.y; this.z += v.z; return this; };
  V3.prototype.sub = function (v) { this.x -= v.x; this.y -= v.y; this.z -= v.z; return this; };
  V3.prototype.multiplyScalar = function (s) { this.x *= s; this.y *= s; this.z *= s; return this; };
  V3.prototype.addScaledVector = function (v, s) { this.x += v.x * s; this.y += v.y * s; this.z += v.z * s; return this; };
  V3.prototype.length = function () { return Math.hypot(this.x, this.y, this.z); };
  V3.prototype.normalize = function () { var l = this.length() || 1; return this.multiplyScalar(1 / l); };
  V3.prototype.distanceTo = function (v) { return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z); };
  V3.prototype.lerp = function (v, t) {
    this.x += (v.x - this.x) * t; this.y += (v.y - this.y) * t; this.z += (v.z - this.z) * t; return this;
  };
  function V2(x, y) { this.x = x || 0; this.y = y || 0; }
  V2.prototype.set = function (x, y) { this.x = x; this.y = y; return this; };
  function Color(c) { this.set(c === undefined ? 0xffffff : c); }
  Color.prototype.set = function (c) {
    if (typeof c === "number") { this.r = ((c >> 16) & 255) / 255; this.g = ((c >> 8) & 255) / 255; this.b = (c & 255) / 255; }
    else if (typeof c === "string" && c[0] === "#") {
      var n = parseInt(c.slice(1), 16); this.r = ((n >> 16) & 255) / 255; this.g = ((n >> 8) & 255) / 255; this.b = (n & 255) / 255;
    } else { this.r = 1; this.g = 1; this.b = 1; }
    return this;
  };
  Color.prototype.setRGB = function (r, g, b) { this.r = r; this.g = g; this.b = b; return this; };
  Color.prototype.setHSL = function (h, s, l) {
    var f = function (n) { var k = (n + h * 12) % 12, a = s * Math.min(l, 1 - l);
      return l - a * Math.max(-1, Math.min(k - 3, Math.min(9 - k, 1))); };
    this.r = f(0); this.g = f(8); this.b = f(4); return this;
  };
  Color.prototype.css = function (a) {
    return "rgba(" + Math.round(this.r * 255) + "," + Math.round(this.g * 255) + "," +
      Math.round(this.b * 255) + "," + (a === undefined ? 1 : a) + ")";
  };
  function Obj3D() {
    this.position = new V3(); this.rotation = new V3(); this.scale = new V3(1, 1, 1);
    this.children = []; this.visible = true; this.matrix = { elements: new Array(16).fill(0) };
    this.userData = {};
  }
  Obj3D.prototype.add = function (o) { if (o) { o.parent = this; this.children.push(o); } return this; };
  Obj3D.prototype.remove = function (o) {
    this.children = this.children.filter(function (c) { return c !== o; }); return this;
  };
  Obj3D.prototype.lookAt = function (x, y, z) {
    this._lookAt = (x && typeof x === "object") ? new V3(x.x, x.y, x.z) : new V3(x || 0, y || 0, z || 0);
    return this;
  };
  Obj3D.prototype.updateMatrix = function () {
    var e = this.matrix.elements;
    e[0] = this.scale.x; e[5] = this.scale.y; e[10] = this.scale.z; e[15] = 1;
    e[12] = this.position.x; e[13] = this.position.y; e[14] = this.position.z;
    this._rot = { x: this.rotation.x, y: this.rotation.y, z: this.rotation.z };
    return this;
  };
  Obj3D.prototype.traverse = function (fn) {
    fn(this); this.children.forEach(function (c) { c.traverse(fn); });
  };
  function Scene() { Obj3D.call(this); this.fog = null; this.background = null; }
  Scene.prototype = Object.create(Obj3D.prototype);
  function Group() { Obj3D.call(this); }
  Group.prototype = Object.create(Obj3D.prototype);
  function Camera(fov, aspect, near, far) {
    Obj3D.call(this); this.fov = fov || 50; this.aspect = aspect || 1;
    this.near = near || 0.1; this.far = far || 2000;
  }
  Camera.prototype = Object.create(Obj3D.prototype);
  Camera.prototype.updateProjectionMatrix = function () { return this; };
  function BufferAttribute(array, itemSize) {
    this.array = array; this.itemSize = itemSize || 3;
    this.count = Math.floor(array.length / this.itemSize); this.needsUpdate = false;
  }
  function BufferGeometry() { this.attributes = {}; }
  BufferGeometry.prototype.setAttribute = function (name, attr) { this.attributes[name] = attr; return this; };
  BufferGeometry.prototype.setFromPoints = function (pts) {
    var a = []; pts.forEach(function (p) { a.push(p.x, p.y, p.z); });
    return this.setAttribute("position", new BufferAttribute(new Float32Array(a), 3));
  };
  BufferGeometry.prototype.dispose = function () {};
  function geoFromPoints(pts) {
    var g = new BufferGeometry(); g.setFromPoints(pts); return g;
  }
  function SphereGeometry(r, wSeg, hSeg) {
    r = r || 1; wSeg = Math.min(wSeg || 16, 48); hSeg = Math.min(hSeg || 12, 32);
    var pts = [];
    for (var i = 0; i <= hSeg; i++) {
      var phi = Math.PI * i / hSeg;
      for (var j = 0; j < wSeg; j++) {
        var th = 2 * Math.PI * j / wSeg;
        pts.push(new V3(r * Math.sin(phi) * Math.cos(th), r * Math.cos(phi), r * Math.sin(phi) * Math.sin(th)));
      }
    }
    return geoFromPoints(pts);
  }
  function BoxGeometry(x, y, z) {
    x = (x || 1) / 2; y = (y || 1) / 2; z = (z || 1) / 2; var pts = [];
    [-x, x].forEach(function (a) { [-y, y].forEach(function (b) { [-z, z].forEach(function (c) { pts.push(new V3(a, b, c)); }); }); });
    return geoFromPoints(pts);
  }
  function CylinderGeometry(rt, rb, h, seg) {
    seg = Math.min(seg || 12, 32); h = (h || 1) / 2; var pts = [];
    for (var j = 0; j < seg; j++) {
      var th = 2 * Math.PI * j / seg;
      pts.push(new V3((rt || 0.5) * Math.cos(th), h, (rt || 0.5) * Math.sin(th)));
      pts.push(new V3((rb || 0.5) * Math.cos(th), -h, (rb || 0.5) * Math.sin(th)));
    }
    return geoFromPoints(pts);
  }
  function ConeGeometry(r, h, seg) { return CylinderGeometry(0, r, h, seg); }
  function IcosahedronGeometry(r) { return SphereGeometry(r || 1, 10, 8); }
  function Material(opts) {
    opts = opts || {}; this.color = new Color(opts.color);
    this.opacity = opts.opacity === undefined ? 1 : opts.opacity;
    this.transparent = !!opts.transparent; this.wireframe = !!opts.wireframe;
    this.size = opts.size || 2; this.vertexColors = !!opts.vertexColors;
    this.blending = opts.blending; this.uniforms = opts.uniforms || {};
    this.side = opts.side; this.depthWrite = opts.depthWrite;
  }
  Material.prototype.dispose = function () {};
  function Mesh(geometry, material) {
    Obj3D.call(this); this.geometry = geometry || new BufferGeometry();
    this.material = material || new Material(); this.isMesh = true;
  }
  Mesh.prototype = Object.create(Obj3D.prototype);
  function Points(geometry, material) {
    Mesh.call(this, geometry, material); this.isPoints = true;
  }
  Points.prototype = Object.create(Mesh.prototype);
  function InstancedMesh(geometry, material, count) {
    Mesh.call(this, geometry, material);
    this.count = count || 0; this.isInstancedMesh = true;
    this._instances = [];
    this.instanceMatrix = { needsUpdate: false, array: new Float32Array((count || 0) * 16) };
    this.instanceColor = null;
  }
  InstancedMesh.prototype = Object.create(Mesh.prototype);
  InstancedMesh.prototype.setMatrixAt = function (i, m) {
    var e = (m && m.elements) || [];
    this._instances[i] = { x: e[12] || 0, y: e[13] || 0, z: e[14] || 0 };
  };
  InstancedMesh.prototype.getMatrixAt = function (i, m) {
    var p = this._instances[i] || { x: 0, y: 0, z: 0 };
    if (m && m.elements) { m.elements[12] = p.x; m.elements[13] = p.y; m.elements[14] = p.z; }
  };
  function Light(color, intensity) { Obj3D.call(this); this.color = new Color(color); this.intensity = intensity || 1; }
  Light.prototype = Object.create(Obj3D.prototype);
  function camBasis(camera) {
    var cam = (camera && camera.position) || new V3(0, 0, 100);
    var target = (camera && camera._lookAt) || new V3(0, 0, 0);
    var fwd = new V3(target.x - cam.x, target.y - cam.y, target.z - cam.z).normalize();
    var right = new V3(fwd.z, 0, -fwd.x);
    if (right.length() < 1e-6) right = new V3(1, 0, 0); right.normalize();
    var up = new V3(right.y * fwd.z - right.z * fwd.y, right.z * fwd.x - right.x * fwd.z,
                    right.x * fwd.y - right.y * fwd.x);
    return { cam: cam, fwd: fwd, right: right, up: up };
  }
  function geoRadius(geometry) {
    if (!geometry) return 0;
    if (geometry._jcRadius !== undefined) return geometry._jcRadius;
    var attr = geometry.attributes && geometry.attributes.position, r = 0;
    if (attr && attr.array) {
      for (var i = 0; i < attr.count; i++) {
        var d = Math.hypot(attr.array[i * 3], attr.array[i * 3 + 1], attr.array[i * 3 + 2]);
        if (d > r) r = d;
      }
    }
    geometry._jcRadius = r; return r;
  }
  function Raycaster(origin, direction, near, far) {
    this.params = { InstancedMesh: {}, Points: {}, Line: {}, Mesh: {} };
    this.near = near || 0; this.far = far === undefined ? Infinity : far;
    this.ray = { origin: origin || null,
                 direction: direction ? direction.clone().normalize() : null };
  }
  Raycaster.prototype.set = function (origin, direction) {
    this.ray.origin = origin.clone(); this.ray.direction = direction.clone().normalize();
    return this;
  };
  Raycaster.prototype.setFromCamera = function (ndc, camera) {
    var b = camBasis(camera);
    var tanHalf = Math.tan(((camera && camera.fov) || 55) * Math.PI / 360);
    var aspect = (camera && camera.aspect) || 1;
    var dir = b.fwd.clone()
      .addScaledVector(b.right, (ndc ? ndc.x : 0) * tanHalf * aspect)
      .addScaledVector(b.up, (ndc ? ndc.y : 0) * tanHalf).normalize();
    this.ray.origin = b.cam.clone(); this.ray.direction = dir;
    return this;
  };
  Raycaster.prototype._sphere = function (center, radius, object, instanceId, out) {
    var o = this.ray.origin, d = this.ray.direction;
    var oc = new V3(center.x - o.x, center.y - o.y, center.z - o.z);
    var tca = oc.x * d.x + oc.y * d.y + oc.z * d.z;
    var d2 = oc.length() * oc.length() - tca * tca, r2 = radius * radius;
    if (d2 > r2) return;
    var thc = Math.sqrt(r2 - d2), t = tca - thc;
    if (t < 0) t = tca + thc;
    if (t < this.near || t > this.far) return;
    var hit = { distance: t, object: object,
                point: o.clone().addScaledVector(d, t), jc_bounding_sphere: true };
    if (instanceId !== undefined) hit.instanceId = instanceId;
    out.push(hit);
  };
  Raycaster.prototype.intersectObject = function (object, recursive) {
    var out = [];
    if (!object || !this.ray.origin || !this.ray.direction) return out;
    var self = this;
    (function walk(obj, parentPos) {
      if (!obj || obj.visible === false) return;
      var pos = new V3(parentPos.x + (obj.position ? obj.position.x : 0),
                       parentPos.y + (obj.position ? obj.position.y : 0),
                       parentPos.z + (obj.position ? obj.position.z : 0));
      var scale = obj.scale || new V3(1, 1, 1);
      var maxScale = Math.max(Math.abs(scale.x), Math.abs(scale.y), Math.abs(scale.z));
      if (obj.isInstancedMesh) {
        var thr = (self.params.InstancedMesh && self.params.InstancedMesh.threshold) || 0;
        var rad = geoRadius(obj.geometry) * maxScale + thr;
        for (var i = 0; i < obj.count; i++) {
          var inst = obj._instances[i]; if (!inst) continue;
          self._sphere(new V3(pos.x + inst.x, pos.y + inst.y, pos.z + inst.z),
                       rad, obj, i, out);
        }
      } else if (obj.isMesh) {
        var kind = obj.isPoints ? "Points" : "Mesh";
        var thr2 = (self.params[kind] && self.params[kind].threshold) || 0;
        self._sphere(pos, geoRadius(obj.geometry) * maxScale + thr2, obj, undefined, out);
      }
      if (recursive !== false) {
        (obj.children || []).forEach(function (ch) { walk(ch, pos); });
      }
    })(object, new V3());
    out.sort(function (a, b) { return a.distance - b.distance; });
    return out;
  };
  Raycaster.prototype.intersectObjects = function (objects, recursive) {
    var out = [], self = this;
    (objects || []).forEach(function (o) {
      out = out.concat(self.intersectObject(o, recursive));
    });
    out.sort(function (a, b) { return a.distance - b.distance; });
    return out;
  };
  function rotate(p, rot) {
    var x = p.x, y = p.y, z = p.z, c, s, t;
    if (rot.y) { c = Math.cos(rot.y); s = Math.sin(rot.y); t = x * c + z * s; z = -x * s + z * c; x = t; }
    if (rot.x) { c = Math.cos(rot.x); s = Math.sin(rot.x); t = y * c - z * s; z = y * s + z * c; y = t; }
    if (rot.z) { c = Math.cos(rot.z); s = Math.sin(rot.z); t = x * c - y * s; y = x * s + y * c; x = t; }
    return { x: x, y: y, z: z };
  }
  function Renderer(opts) {
    opts = opts || {};
    this.domElement = (typeof document !== "undefined") ? document.createElement("canvas") : { style: {} };
    this._w = 640; this._h = 420; this._clear = null;
    if (this.domElement.style) { this.domElement.style.display = "block"; }
  }
  Renderer.prototype.setSize = function (wdt, hgt) {
    this._w = wdt || this._w; this._h = hgt || this._h;
    this.domElement.width = this._w; this.domElement.height = this._h;
  };
  Renderer.prototype.setPixelRatio = function () {};
  Renderer.prototype.setClearColor = function (c, a) { this._clear = new Color(c).css(a); };
  Renderer.prototype.setAnimationLoop = function (fn) {
    var self = this; this._loop = fn;
    if (typeof requestAnimationFrame !== "undefined") {
      var tick = function (t) { if (self._loop) { self._loop(t); requestAnimationFrame(tick); } };
      requestAnimationFrame(tick);
    }
  };
  Renderer.prototype.dispose = function () { this._loop = null; };
  Renderer.prototype.render = function (scene, camera) {
    var canvas = this.domElement;
    if (!canvas.getContext) return;
    var ctx = canvas.getContext("2d"), W = canvas.width || this._w, H = canvas.height || this._h;
    ctx.fillStyle = this._clear || "rgba(5,6,8,1)"; ctx.fillRect(0, 0, W, H);
    var basis = camBasis(camera), cam = basis.cam, fwd = basis.fwd,
        right = basis.right, up = basis.up;
    var focal = (H / 2) / Math.tan(((camera && camera.fov) || 55) * Math.PI / 360);
    function project(p) {
      var d = { x: p.x - cam.x, y: p.y - cam.y, z: p.z - cam.z };
      var cz = d.x * fwd.x + d.y * fwd.y + d.z * fwd.z;
      if (cz < 0.1) return null;
      var cx = d.x * right.x + d.y * right.y + d.z * right.z;
      var cy = d.x * up.x + d.y * up.y + d.z * up.z;
      return { x: W / 2 + cx * focal / cz, y: H / 2 - cy * focal / cz, z: cz };
    }
    var draw = [];
    function collect(obj, parent) {
      if (!obj || obj.visible === false) return;
      var base = parent || { pos: new V3(), rot: new V3(), scale: new V3(1, 1, 1) };
      var pos = new V3(base.pos.x + (obj.position ? obj.position.x : 0),
                       base.pos.y + (obj.position ? obj.position.y : 0),
                       base.pos.z + (obj.position ? obj.position.z : 0));
      var rot = obj.rotation || new V3();
      var scale = obj.scale || new V3(1, 1, 1);
      if (obj.isInstancedMesh) {
        var colAttr = (obj.geometry && obj.geometry.attributes &&
          (obj.geometry.attributes.instanceColor || obj.geometry.attributes.color)) ||
          obj.instanceColor;
        for (var i = 0; i < obj.count; i++) {
          var inst = obj._instances[i]; if (!inst) continue;
          var c = null;
          if (colAttr && colAttr.array) {
            var a = colAttr.array, k = i * (colAttr.itemSize || 3);
            c = "rgba(" + Math.round((a[k] || 0) * 255) + "," + Math.round((a[k + 1] || 0) * 255) +
                "," + Math.round((a[k + 2] || 0) * 255) + ",0.9)";
          }
          draw.push({ p: new V3(pos.x + inst.x, pos.y + inst.y, pos.z + inst.z),
                      c: c || (obj.material.color ? obj.material.color.css(obj.material.opacity) : "#00ff88"), s: 2 });
        }
      } else if (obj.isMesh && obj.geometry && obj.geometry.attributes.position) {
        var attr = obj.geometry.attributes.position, arr = attr.array;
        var colA = obj.geometry.attributes.color;
        var step = Math.max(1, Math.floor(attr.count / 4000));
        for (var j = 0; j < attr.count; j += step) {
          var local = { x: arr[j * 3] * scale.x, y: arr[j * 3 + 1] * scale.y, z: arr[j * 3 + 2] * scale.z };
          var rp = rotate(local, rot);
          var cc = null;
          if (colA && colA.array) {
            cc = "rgba(" + Math.round((colA.array[j * 3] || 0) * 255) + "," +
              Math.round((colA.array[j * 3 + 1] || 0) * 255) + "," +
              Math.round((colA.array[j * 3 + 2] || 0) * 255) + ",0.9)";
          }
          draw.push({ p: new V3(pos.x + rp.x, pos.y + rp.y, pos.z + rp.z),
                      c: cc || (obj.material.color ? obj.material.color.css(obj.material.opacity) : "#00ff88"),
                      s: obj.isPoints ? Math.max(1, (obj.material.size || 2) / 2) : 1.4 });
        }
      }
      (obj.children || []).forEach(function (ch) {
        collect(ch, { pos: pos, rot: rot, scale: scale });
      });
    }
    collect(scene, null);
    draw.sort(function (a, b) { return 0; });
    var drawn = 0;
    draw.forEach(function (d) {
      var s = project(d.p); if (!s) return;
      ctx.fillStyle = d.c;
      ctx.beginPath(); ctx.arc(s.x, s.y, d.s, 0, 6.2832); ctx.fill(); drawn++;
    });
    ctx.fillStyle = "rgba(161,161,170,0.8)"; ctx.font = "10px monospace";
    ctx.fillText("[jc-three local canvas2d pts=" + drawn + "]", 8, H - 8);
    this._lastDrawn = drawn;
  };
  w.THREE = {
    Vector2: V2, Vector3: V3, Color: Color, Scene: Scene, Group: Group,
    PerspectiveCamera: Camera, OrthographicCamera: Camera,
    WebGLRenderer: Renderer, BufferGeometry: BufferGeometry,
    BufferAttribute: BufferAttribute, InstancedBufferAttribute: BufferAttribute,
    SphereGeometry: SphereGeometry, BoxGeometry: BoxGeometry,
    CylinderGeometry: CylinderGeometry, ConeGeometry: ConeGeometry,
    IcosahedronGeometry: IcosahedronGeometry,
    MeshBasicMaterial: Material, MeshPhongMaterial: Material,
    PointsMaterial: Material, ShaderMaterial: Material, LineBasicMaterial: Material,
    Mesh: Mesh, Points: Points, InstancedMesh: InstancedMesh, Object3D: Obj3D,
    AmbientLight: Light, PointLight: Light, DirectionalLight: Light,
    FogExp2: function (color, density) { this.color = new Color(color); this.density = density; },
    Fog: function (color, near, far) { this.color = new Color(color); this.near = near; this.far = far; },
    Raycaster: Raycaster,
    AdditiveBlending: 2, NormalBlending: 1, DoubleSide: 2, BackSide: 1, FrontSide: 0,
    __jc_local: true
  };
})(typeof window !== "undefined" ? window : globalThis);
