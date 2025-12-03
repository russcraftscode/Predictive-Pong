"""
Filename: neural.py
Author: Russell Johnson
Date: 2025-12-02
Version: 2.0
Description: Manages a MLP neural network. Upgraded from preivious version in that it
             - no longer manages individual neurons, but simulates entire layers at once
                  with matrix math
             - has been converted to use numpy arrays for all internal matrix math instead
                  of standard python lists. This should increase processing speed
"""
import copy
import numpy as np



class Layer:
    """
    Simulates an entire layer of neurons in a MLP. This is a dense network where each
    neuron in a layer recives the same inputs as all the other neurons in that layer
    """

    def __init__(self, input_size, neuron_count, activation_type):
        """
        Creates a layer of neurons for a MLP network
        :param input_size: the number of inputs each neuron will have
        :param neuron_count: the number of simulated neurons in this layer
        :param activation_type: neuron activation function ('b" binary, 's' sigmoid)
        """
        self.weights = np.zeros([neuron_count, input_size])  # row for each neuron, col for each weight
        self.inputs = np.zeros(input_size)
        self.thresholds = np.zeros(neuron_count)
        self.outputs = np.zeros(neuron_count)
        self.activation_type = activation_type
        self.layer_size = neuron_count
        self.input_size = input_size

    def calc(self):
        """
        Solves the dot product of each neuron's weights and its inputs. If the product
        is greater than that neuron's threshold it activates and gives a 1 output
        :return:
        """
        for neuron_index in range(self.layer_size):
            dot_prod = np.dot(self.weights[neuron_index], self.inputs)
            if self.activation_type == 'b':  # binary activations
                # just has to clear threshold
                if dot_prod >= self.thresholds[neuron_index]:
                    self.outputs[neuron_index] = 1.0
                else:
                    self.outputs[neuron_index] = 0.0
            elif self.activation_type == 's':  # sigmoid activations
                # using "threshold" as the subtraction bias
                self.outputs[neuron_index] = 1.0 / (1.0 +
                                                    np.exp(0 - (dot_prod - self.thresholds[neuron_index]))
                                                    )
        return self.outputs

    def get_required_values(self):
        """
        Calculates the number of values needed to completely populate this layer's parameters
        :return: value requirement
        """
        required_values = 0
        # weights per neuron
        required_values = self.input_size
        # add in the threshold
        required_values += 1
        # total for all neurons
        required_values *= self.layer_size
        return required_values


    def to_string(self):
        display_str = f"Size {self.layer_size}\n"
        for i in range (self.layer_size):
            display_str += f"Threshold: {self.thresholds[i]:5.3f} Weights"
            for j in range(self.input_size):
                display_str += f" {self.weights[i,j]:5.3f},"
            display_str += "\n"
        return display_str





class Network:
    def __init__(self, input_size, output_size, hidden_layer_count, hidden_layer_size):
        #self.layer_outputs = []

        # create input layer with 1 nuron for each input
        self.input_layer = Layer(input_size, input_size, 's')

        # create the 1st hidden layer - the inputs for this layer = the number of neurons in the input layer
        self.hidden_layers = [Layer(input_size, hidden_layer_size, 's')]

        # create any remaining hidden layers - these layers will have inputs = to the hidden layer size
        for i in range(hidden_layer_count - 1):
            self.hidden_layers.append(Layer(hidden_layer_size, hidden_layer_size, 's'))

        # create the output layer - NOTE: in this version it is just one neuron
        self.output_layer = Layer(hidden_layer_size, 1, 's')

        # get the required values for the entire network
        self.required_values = self.input_layer.get_required_values()
        for layer in self.hidden_layers:
            self.required_values += layer.get_required_values()
        self.required_values += self.output_layer.get_required_values()

        #elf.values = []

        #self.layer_outputs = []

    def get_value_reqs(self):
        return self.required_values

    def load_values(self, values):
        """
        Load numbers from values list into each layer in the network
        :param values: list of float values to load into the network
        """
        value_index = 0  # cursor to keep track of where we are in the values list
        # check to see if the number of values is correct before proceeding
        if len(values) == self.required_values:

            #load the input layer neurons
            # thresholds
            for n_index in range(self.input_layer.layer_size):
                self.input_layer.thresholds[n_index] = values[value_index]
                value_index += 1 # move the cursor
            # weights
            for n_index in range(self.input_layer.layer_size):
                for w_index in range(self.input_layer.input_size):
                    self.input_layer.weights[n_index, w_index] = values[value_index]
                    value_index += 1 # move the cursor

            #load the hidden layer neurons
            for l_index in range(len(self.hidden_layers)):
                # thresholds
                for n_index in range(self.hidden_layers[l_index].layer_size):
                    self.hidden_layers[l_index].thresholds[n_index] = values[value_index]
                    value_index += 1 # move the cursor
                # weights
                for n_index in range(self.hidden_layers[l_index].layer_size):
                    for w_index in range(self.hidden_layers[l_index].input_size):
                        self.hidden_layers[l_index].weights[n_index, w_index] = values[value_index]
                        value_index += 1 # move the cursor

            #load the output layer neurons
            # thresholds
            for n_index in range(self.output_layer.layer_size):
                self.output_layer.thresholds[n_index] = values[value_index]
                value_index += 1 # move the cursor
            # weights
            for n_index in range(self.output_layer.layer_size):
                for w_index in range(self.output_layer.input_size):
                    self.output_layer.weights[n_index, w_index] = values[value_index]
                    value_index += 1 # move the cursor
        else:
            print(f"ERROR: Tried to load {len(values)} sized value list into {self.required_values} network")

    def load_inputs(self, inputs):
        """
        Loads inputs into the layers
        :param inputs: list of inputs
        """
        self.inputs = np.array(inputs)



    def calc(self):
        '''Calculates network
        Returns output values as a list'''

        # calculate the input layer
        self.input_layer.inputs = self.inputs
        # calculate the 1st hidden layer
        self.hidden_layers[0].inputs = self.input_layer.calc()
        hidden_output = self.hidden_layers[0].calc()
        #calculate any additional hidden layers
        for hidden_layer_index in range (1,len(self.hidden_layers)):
            self.hidden_layers[hidden_layer_index].inputs = hidden_output
            hidden_output = self.hidden_layers[hidden_layer_index].calc()
        # calculate the output
        self.output_layer.inputs = hidden_output
        self.output = self.output_layer.calc().copy() # best to make this unique
        return self.output



def main():

    network = Network(2,2,1,3)

    values = [(1.357*x)*((-1)**x) for x in range (network.get_value_reqs())]

    network.load_values(values)

    print(network.input_layer.to_string())
    for layer in network.hidden_layers:
        print(layer.to_string())
    print(network.output_layer.to_string())



if __name__ == "__main__":
    main()
