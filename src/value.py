import math

class Value:
    def __init__(self, data, label: str | None = None, parents: tuple = (), op: str | None = None):
        self.data = data
        self.label = label
        self.parents = parents
        self.op = op
        self.grad = 0.0
        self._backward = lambda: None # placeholder for the backward function that responsible to calculate the gradient of the parents variables

    def __repr__(self):
        return f"Value({self.data})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, parents=(self, other), op='+')

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, parents=(self, other), op='*')
        def _backward():
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data

        out._backward = _backward
        return out



    def tanh(self):
        out = Value((math.exp(self.data) - 1) / (math.exp(self.data) + 1), parents=(self,), op='tanh')

        def _backward():
            self.grad += (1 - self.tanh().data ** 2) * out.grad

        out._backward = _backward

        return out

    def relu(self):
        out = Value(max(0, self.data), parents=(self,), op='relu')

        def _backward():
            self.grad += (out.data > 0) * out.grad

        out._backward = _backward
        
        return out

    def backward(self):
        self.grad = 1.0

        # Build the 
        visited = set()
        topo = []

        def build_topo(node):
            if node not in visited:
                visited.add(node)
                for parent in node.parents:
                    build_topo(parent)
                topo.append(node)

        build_topo(self)

        for node in reversed(topo):
            node._backward()
        