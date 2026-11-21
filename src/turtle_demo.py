import turtle
import numpy


wn = turtle.Screen()
draw = turtle.Turtle()
i = -100
while i < 100:
    draw.goto(i,numpy.exp(0-(i*i))*100)
    i = i + 1
wn.mainloop()
