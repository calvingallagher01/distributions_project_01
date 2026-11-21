from manim import Circle, Create, Scene, Text, Write


class HelloScene(Scene):
    def construct(self):
        self.play(Create(Circle()), Write(Text("Hello")))
        self.wait()
