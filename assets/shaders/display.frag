#version 460 core
in vec2 vUV;
layout(location = 0) out vec4 FragColor;

uniform sampler2D uOutputTex;

void main() {
    FragColor = texture(uOutputTex, vUV);
}
