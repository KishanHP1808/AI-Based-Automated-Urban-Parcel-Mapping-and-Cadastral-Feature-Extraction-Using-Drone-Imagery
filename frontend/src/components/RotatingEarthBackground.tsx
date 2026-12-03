import React, { useEffect, useRef } from "react";

interface Props {
  variant?: "auth" | "workspace";
  paused?: boolean;
}

const VERT_SRC = `
attribute vec2 a_pos;
varying vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAG_SRC = `
precision highp float;

varying vec2 v_uv;

uniform vec2 u_res;
uniform vec2 u_center;
uniform float u_radius;
uniform float u_rot;
uniform float u_cloudRot;
uniform float u_opacity;
uniform sampler2D u_earth;
uniform sampler2D u_clouds;
uniform sampler2D u_specular;

const float PI = 3.14159265359;

// Rotate vector around X axis (axial tilt)
vec3 rotX(vec3 v, float a) {
  float c = cos(a);
  float s = sin(a);
  return vec3(v.x, v.y * c - v.z * s, v.y * s + v.z * c);
}

// Rotate vector around Z axis (obliquity roll)
vec3 rotZ(vec3 v, float a) {
  float c = cos(a);
  float s = sin(a);
  return vec3(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
}

void main() {
  vec2 px = vec2(v_uv.x * u_res.x, (1.0 - v_uv.y) * u_res.y);
  vec2 d = (px - u_center) / u_radius;
  float r2 = dot(d, d);

  // Subtle natural outer atmospheric glow outside the limb (earth green)
  if (r2 > 1.0) {
    float dist = sqrt(r2);
    float halo = exp(-(dist - 1.0) * 11.5) * 0.40;
    vec3 atmoColor = vec3(0.18, 0.56, 0.36) * halo * u_opacity;
    gl_FragColor = vec4(atmoColor, halo * 0.72 * u_opacity);
    return;
  }

  // Anti-aliased limb edge
  float r = sqrt(r2);
  float edgeAA = smoothstep(1.0, 0.993, r);

  // Sphere surface normal in view space (Y-up, Z toward camera)
  float z = sqrt(max(0.0, 1.0 - r2));
  vec3 N = normalize(vec3(d.x, -d.y, z));
  vec3 V = vec3(0.0, 0.0, 1.0);

  // Apply realistic Earth axial tilt (~20 deg tilt toward viewer & 14 deg roll)
  vec3 P = rotX(N, -0.22);
  P = rotZ(P, 0.24);

  // Convert 3D point on unit sphere to equirectangular UV
  float lon = atan(P.x, P.z); // [-PI, PI], +X is East
  float lat = asin(clamp(P.y, -1.0, 1.0)); // [-PI/2, PI/2], +Y is North

  float u = fract(0.5 + lon / (2.0 * PI) - u_rot);
  float v = 0.5 - lat / PI; // top of image (v=0) is North Pole

  float uCloud = fract(0.5 + lon / (2.0 * PI) - u_cloudRot);

  vec3 dayCol = texture2D(u_earth, vec2(u, v)).rgb;
  float cloudVal = texture2D(u_clouds, vec2(uCloud, v)).r;
  float specMask = texture2D(u_specular, vec2(u, v)).r;

  // Natural sunlight from upper-left-front
  vec3 L = normalize(vec3(-0.72, 0.34, 0.60));
  float ndotl = dot(N, L);
  float diffuse = smoothstep(-0.18, 0.85, ndotl);
  // Subtle ambient earthshine on the night hemisphere so continents remain softly legible
  float light = mix(0.11, 1.05, diffuse);

  // Ocean specular glint on sunlit water
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 28.0) * specMask * max(ndotl, 0.0) * 0.24;

  // Blend realistic cloud cover over surface
  vec3 surface = dayCol * light + vec3(0.78, 0.94, 0.84) * spec;
  vec3 cloudColor = vec3(0.94, 0.98, 0.95) * mix(0.12, 0.96, diffuse);
  vec3 col = mix(surface, cloudColor, clamp(cloudVal * 0.76, 0.0, 0.76));

  // Atmospheric Fresnel rim in subtle earth green
  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.6);
  vec3 atmoRim = vec3(0.24, 0.68, 0.42) * fresnel * (0.45 + 0.55 * max(ndotl, 0.0));
  col += atmoRim * 0.62;

  // Subtle dark-forest twilight tint on the night limb
  col = mix(col, col * vec3(0.62, 0.86, 0.72), (1.0 - diffuse) * 0.35);

  float alpha = edgeAA * u_opacity;
  gl_FragColor = vec4(col * alpha, alpha);
}
`;

function compileShader(gl: WebGLRenderingContext, type: number, src: string): WebGLShader | null {
  const sh = gl.createShader(type);
  if (!sh) return null;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh);
    return null;
  }
  return sh;
}

function loadTexture(gl: WebGLRenderingContext, url: string, wrapS: number): Promise<WebGLTexture | null> {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const tex = gl.createTexture();
      if (!tex) return resolve(null);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      resolve(tex);
    };
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

export const RotatingEarthBackground: React.FC<Props> = ({
  variant = "workspace",
  paused = false,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const pausedRef = useRef(paused);
  pausedRef.current = paused;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const gl = canvas.getContext("webgl", {
      alpha: true,
      antialias: variant === "auth",
      premultipliedAlpha: true,
      powerPreference: "low-power",
    });
    if (!gl) return;

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) return;

    const prog = gl.createProgram();
    if (!prog) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW
    );

    const aPos = gl.getAttribLocation(prog, "a_pos");
    const uRes = gl.getUniformLocation(prog, "u_res");
    const uCenter = gl.getUniformLocation(prog, "u_center");
    const uRadius = gl.getUniformLocation(prog, "u_radius");
    const uRot = gl.getUniformLocation(prog, "u_rot");
    const uCloudRot = gl.getUniformLocation(prog, "u_cloudRot");
    const uOpacity = gl.getUniformLocation(prog, "u_opacity");
    const uEarth = gl.getUniformLocation(prog, "u_earth");
    const uClouds = gl.getUniformLocation(prog, "u_clouds");
    const uSpecular = gl.getUniformLocation(prog, "u_specular");

    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

    let disposed = false;
    let rafId = 0;
    let width = 0;
    let height = 0;
    // Start facing South Asia / India (~77°E -> u = 0.714 when rot = 0.786)
    let rot = 0.786;
    let cloudRot = 0.786;
    let lastTime = performance.now();
    let lastDraw = 0;
    const minFrameMs = variant === "workspace" ? 42 : 20;

    let texEarth: WebGLTexture | null = null;
    let texClouds: WebGLTexture | null = null;
    let texSpecular: WebGLTexture | null = null;
    let texturesReady = false;

    const resize = () => {
      const rawDpr = window.devicePixelRatio || 1;
      const dpr = variant === "workspace" ? 1 : Math.min(rawDpr, 1.5);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      gl.viewport(0, 0, canvas.width, canvas.height);
    };

    resize();
    window.addEventListener("resize", resize);

    const drawFrame = () => {
      if (!texturesReady || !texEarth) return;
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      gl.useProgram(prog);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

      const minDim = Math.min(width, height);
      const radius =
        variant === "auth"
          ? Math.max(220, Math.min(minDim * 0.43, 370))
          : Math.max(260, Math.min(minDim * 0.47, 440));
      const cx = variant === "auth" ? width * 0.5 : width * 0.58;
      const cy = variant === "auth" ? height * 0.5 : height * 0.53;
      const opacity = variant === "auth" ? 0.62 : 0.46;

      gl.uniform2f(uRes, width, height);
      gl.uniform2f(uCenter, cx, cy);
      gl.uniform1f(uRadius, radius);
      gl.uniform1f(uRot, rot);
      gl.uniform1f(uCloudRot, cloudRot);
      gl.uniform1f(uOpacity, opacity);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texEarth);
      gl.uniform1i(uEarth, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, texClouds || texEarth);
      gl.uniform1i(uClouds, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, texSpecular || texEarth);
      gl.uniform1i(uSpecular, 2);

      gl.drawArrays(gl.TRIANGLES, 0, 6);
    };

    const render = (now: number) => {
      if (disposed) return;

      if (pausedRef.current || document.hidden) {
        lastTime = now;
        rafId = window.setTimeout(() => {
          if (!disposed) rafId = requestAnimationFrame(render);
        }, 250) as unknown as number;
        return;
      }

      if (now - lastDraw >= minFrameMs) {
        const dt = Math.min((now - lastTime) / 1000, 0.1);
        lastTime = now;
        lastDraw = now;

        if (!prefersReduced) {
          // Gentle, natural planetary rotation (~1 full turn every ~95 seconds)
          rot = (rot + dt / 95) % 1;
          cloudRot = (cloudRot + dt / 82) % 1;
        }
        drawFrame();
      }

      if (!prefersReduced) {
        rafId = requestAnimationFrame(render);
      }
    };

    Promise.all([
      loadTexture(gl, "/textures/earth-blue-marble.jpg", gl.REPEAT),
      loadTexture(gl, "/textures/earth-clouds.png", gl.REPEAT),
      loadTexture(gl, "/textures/earth-specular.jpg", gl.REPEAT),
    ]).then(([e, c, s]) => {
      if (disposed) return;
      texEarth = e;
      texClouds = c;
      texSpecular = s;
      texturesReady = Boolean(e);
      lastTime = performance.now();
      rafId = requestAnimationFrame(render);
    });

    const onVisibility = () => {
      if (!document.hidden && !prefersReduced && texturesReady) {
        lastTime = performance.now();
        cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(render);
      }
    };
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      clearTimeout(rafId);
      window.removeEventListener("resize", resize);
      document.removeEventListener("visibilitychange", onVisibility);
      if (texEarth) gl.deleteTexture(texEarth);
      if (texClouds) gl.deleteTexture(texClouds);
      if (texSpecular) gl.deleteTexture(texSpecular);
      gl.deleteBuffer(buf);
      gl.deleteProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
    };
  }, [variant]);

  return (
    <div
      aria-hidden="true"
      className="fixed inset-0 pointer-events-none overflow-hidden z-0"
    >
      <canvas ref={canvasRef} className="block w-full h-full" />
    </div>
  );
};
