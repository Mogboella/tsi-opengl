cmake_minimum_required(VERSION 3.10)
project(tempinv)

set(CMAKE_CXX_STANDARD 17) 


find_package(OpenGL REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(assimp CONFIG REQUIRED)


add_executable(tempinv 
    src/main.cpp 
    external/glad/src/glad.c
    external/imgui/imgui.cpp
    external/imgui/imgui_draw.cpp
    external/imgui/imgui_tables.cpp
    external/imgui/imgui_widgets.cpp
    external/imgui/imgui_impl_glfw.cpp
    external/imgui/imgui_impl_opengl3.cpp
)


target_include_directories(tempinv PRIVATE 
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/external/glad/include
    ${CMAKE_SOURCE_DIR}/external/imgui
)


target_link_libraries(tempinv PRIVATE 
    glfw 
    assimp::assimp 
    glm::glm 
    ${OPENGL_LIBRARIES}
    ${CMAKE_DL_LIBS} 
)


add_compile_definitions(GL_SILENCE_DEPRECATION)
