"""
Filename: genetics.py
Author: Russell Johnson
Date: 2025-12-02
Version: 1.1
Description: Creates and handles genomes for genetic algorithms. Groups genomes into generations.
             Receives fitness scores. Breeds a new generation based off fitness scores.
"""

import statistics
import random


def calc_breed_scores(winner_scores):
    """
    Create a weighted index list that favours higher‑scoring genomes.

    :param winner_scores: Scores of the genomes that survived the previous generation.
    :return: List of genome indices; an index appears more often the higher its score.
    :raises ValueError: If ``winner_scores`` is empty.
    """

    winner_avg_score = statistics.mean(winner_scores)
    winner_stan_devs = []
    winner_breed_scores = []

    key_list = []
    winner_scores_stdev = statistics.stdev(winner_scores)
    if winner_scores_stdev == 0: #if somehow all scores are the same just make a key with 1 entry for each winner
        #print(f"{winner_scores_stdev=}")  # DEBUG
        for i in range(len(winner_scores)): key_list.append(i)
    else:
        #print(f"{winner_avg_score=}") #DEBUG
        #print(f"{winner_scores_stdev=}") #DEBUG
        for winner_score in winner_scores:
            winner_stan_devs.append((winner_score - winner_avg_score) / winner_scores_stdev)
        least_stdev = min(winner_stan_devs)  # find the lowest value and add it to all values to make everything positive
        for i in range(len(winner_stan_devs)):
            winner_breed_scores.append(int((winner_stan_devs[i] - least_stdev) * 10 + 1))
        for i, value in enumerate(winner_breed_scores):
            for j in range(value): key_list.append(i)
    return key_list

def bin_len_req(val_reqs, max_val, signed):
    """
    Compute the total number of bits required to store a set of integer values.

    :param val_reqs: Number of distinct values that must be encoded.
    :param max_val: Maximum absolute value that may appear.
    :param signed: ``True`` if values can be negative; ``False`` otherwise.
    :return: Total bits needed (bits per value multiplied by ``val_reqs``).
    """

    #val_range = max_val-min_val
    bin_value = 1
    bin_digit_count = 1
    #count up in binary until we reach a number that can be expressed in the current binary number length
    while max_val > (bin_value+(bin_value-1)): #because a binary number maxes out a 1 less than the value of it's biggest digit
        bin_value = bin_value * 2
        bin_digit_count += 1
    if signed == True:
        bin_digit_count += 1
    return bin_digit_count * val_reqs



class Genome:

    def __init__(self, binary = None):
        """
       Initialise a genome.

       :param binary: Optional initial binary chromosome; if omitted an empty genome is created.
       """
        self.bin = []
        if binary != None:self.bin = binary
        self.score = 0

    def rate_score(self, score):
        """
        Set the genome's absolute score, overwriting any previous value.

        :param score: New score for the genome.
        """
        self.score = score

    def get_bin_len(self):
        """
        Return the length of the genome's binary chromosome.

        :return: Number of bits stored in the genome.
        """
        return len(self.bin)

    def load_bin(self, bin):
        """
        Replace the current chromosome with a new one.

        :param bin: New binary representation.
        """
        self.bin = bin

    def add_score(self, score):
        """
        Increment the genome's score by the supplied amount.

        :param score: Amount to add.
        """
        self.score += score

    def get_score(self):
        """
       Retrieve the genome's current score.

       :return: Accumulated score.
       """
        return self.score

    def random_genome(self, bin_size):
        """
       Populate the genome with a random binary chromosome.

       :param bin_size: Desired length of the chromosome.
       """
        self.bin = [random.choice([True, False]) for b in range(bin_size)]

    def get_bin(self):
        """
       Return the raw binary chromosome.

       :return: List of boolean bits representing the genome.
       """
        return self.bin


class Generation:
    def __init__(self, gen_size = None, bin_size = None, gen_rand = None):
        """
       Create a new generation that is composed of many genomes

       :param gen_size: Desired number of genomes (used only if ``gen_rand`` is True).
       :param bin_size: Length of each genome's binary chromosome (used only if ``gen_rand`` is True).
       :param gen_rand: When ``True`` a random population is generated immediately.
       """
        self.genomes = []
        self.ranked = {}
        self.gen_count = -1
        self.winners = []
        self.high_score = None
        self.best_genome = None
        self.ave_score = None
        if gen_rand == True:
            self.bin_size = bin_size
            self.gen_size = gen_size
            self.rand_gen()
        else:
            self.bin_size = 0
            self.gen_size = 0

    def breed_gen(self, winners, gen_size, mutation_rate, carry_winners):
        """
         Produce a new generation by breeding the supplied winners.

         :param winners: Genomes that survived the previous generation.
         :param gen_size: Target size of the new generation.
         :param mutation_rate: Probability (0‑1) that any given bit mutates.
         :param carry_winners: If ``True`` the original winners are copied unchanged into the new generation.
         """
        winner_pool_size = len(winners)
        # insert previous winners directly into this gen if requested
        if carry_winners:
            for winner in winners:
                self.genomes.append(Genome(binary=winner.get_bin()))
        #make key list of winning scores that has higher scoring genomes overrepresented
        winner_scores = []
        for winner in winners:
            winner_scores.append(winner.get_score())
        key_values = calc_breed_scores(winner_scores)
        # print(key_values) #DEBUG
        genomes_to_breed_num = gen_size - len(self.genomes)
        # breed the new genomes
        for i in range(genomes_to_breed_num):
            # pick an which genomes we will be combining
            bin_a_index = key_values[random.randint(0, len(key_values) - 1)]
            bin_b_index = key_values[random.randint(0, len(key_values) - 1)]
            # get the binaries of both of those genomes
            bin_a = winners[bin_a_index].get_bin()
            bin_b = winners[bin_b_index].get_bin()
            # splice them together
            bin_len = len(bin_a)
            splice_point = random.randint(0, bin_len - 1)
            new_bin = bin_a[0:splice_point] + bin_b[splice_point:]
            # mutate each binary gene if random is less than mutation rate
            for b in range(len(new_bin)):#for some reason we have to use elements counters and not itterate thru the elements themselves
                r = random.random()
                if r < mutation_rate: new_bin[b] = not new_bin[b]
            # add new genome to the generation
            self.genomes.append(Genome())
            self.genomes[-1].load_bin(new_bin)
        self.gen_size = len(self.genomes)

    def get_gen_size(self):
        return self.gen_size

    def rand_gen(self):
        """
       Populate the generation with completely random genomes.
       """
        for genome_count in range(self.gen_size):
            self.genomes.append(Genome())
        for temp_genome in self.genomes:
            temp_genome.random_genome(self.bin_size)
        self.gen_size = len(self.genomes)

    def get_genome(self, g_id):
        return self.genomes[g_id]

    def get_bin(self, g_id):
        return self.genomes[g_id].get_bin()

    def rank_genomes(self):
        """
        Rank all genomes by score in descending order.

        Populates ``self.ranked`` as a list of ``(Genome, score)`` tuples,
        and updates ``self.ave_score`` and ``self.high_score``.

        :return: Sorted list of ``(Genome, score)`` tuples.
        """
        self.ranked = {}
        scores = []
        for temp_genome in self.genomes:
            self.ranked[temp_genome] = temp_genome.get_score()
            scores.append(temp_genome.get_score())
        self.ranked = sorted(self.ranked.items(), key=lambda x: x[1], reverse=True)
        self.ave_score = statistics.mean(scores)
        self.high_score = self.ranked[0][1]
        self.best_genome = self.ranked[0][0]
        return self.ranked

    def get_high_score(self):
        """
       Compute and return the highest score among all genomes.

       :return: Maximum score found.
       """
        hi_score = 0
        for temp_genome in self.genomes:
            if temp_genome.get_score() > hi_score: hi_score = temp_genome.get_score()
        self.high_score = hi_score
        # print(f"high score in method {hi_score}") #DEBUG
        return hi_score

    def add_score(self, g_ID, score):
        """
       Add ``score`` to the genome identified by ``g_ID``.

       :param g_ID: Index of the genome to modify.
       :param score: Amount to add.
       """
        self.genomes[g_ID].add_score(score)

    def get_winners(self, winner_pool_size):
        """
        Return the top ``winner_pool_size`` genomes after ranking.

        :param winner_pool_size: Number of top genomes to retrieve.
        :return: List of the best ``Genome`` objects.
        """
        self.rank_genomes()
        self.winners = []
        for w in range(winner_pool_size):
            self.winners.append(self.ranked[w][0])
        return self.winners

    def get_average_score(self):
        return self.ave_score

    def get_top(self):
        """
        Retrieve the genome with the highest score.

        :return: The best ``Genome`` instance, or ``None`` if ranking has not been performed.
        """
        return self.best_genome

    def score_genome(self, genome_ID, score):
        self.genomes[genome_ID].add_score(score)

