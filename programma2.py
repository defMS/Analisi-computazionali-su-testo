import sys
import nltk
import math
from nltk import bigrams
from nltk import trigrams

punteggiatura= [".", ":","!","?",",",";","(",")","[","]"]
aggettivi= ["JJ", "JJR", "JJS"]
avverbi= ["RB", "JJR", "JJS"]
sostantivi= ["NN","NNS", "NNP", "NNPS"]


# LE 10 PoS(Part-of-Speach) PIÙ FREQUENTI (con e senza punteggiatura) 
def dieciposfreq(TokenPOS):
    pos= [] #lista con punteggiatura
    pos_no_punt= [] #lista senza punteggiatura
    #faccio la distribuzione di frequenze di tutte e due le liste (con e senza punteggiatura)
    for token in TokenPOS:
        pos.append(token[1]) #mi inserisce in posizione 1 la POS che riguarda quel token (con punt)
        if token[0] not in punteggiatura: #Mi esclude la punteggiatura
            pos_no_punt.append(token[1]) #mi inserisce in posizione 1 la POS che riguarda quel token (senza punt)
    dist_pos= nltk.FreqDist(pos) #distribuzione POS con la punteggiatura
    dist_pos_nopunt= nltk.FreqDist(pos_no_punt) #distribuzione POS senza la punteggiatura
    Pos_punt_freq= dist_pos.most_common(10) # prendo solo i primi 10
    Pos_nopunt_freq= dist_pos_nopunt.most_common(10) # prendo solo i primi 10
    return Pos_punt_freq, Pos_nopunt_freq

# I 10 BIGRAMMI DI PoS PIÙ FREQUENTI (con e senza punteggiatura)
def bigrammi(TokenPOS):
    #Anche qui  creo due liste (una con e una senza punteggiatura).
    Big= nltk.bigrams(TokenPOS)
    POS_big= [] #lista con punteggiatura
    POS_big_noPunt= [] #lista senza punteggiatura
    for bigram in Big:
        POS_big.append ((bigram[0][1], bigram[1][1]))
        if ((bigram[0][0] not in punteggiatura) and (bigram[1][0] not in punteggiatura)): #tolgo gli elementi di punteggiatura
            POS_big_noPunt.append ((bigram[0][1], bigram[1][1]))
#prendo le distribuzioni di frequenze di entrambe le liste dei bigrammi di POS con frequenza maggiore.
    DIST_bigrammi= nltk.FreqDist(POS_big) #con la punteggiatura
    DIST_bigrammi_noPunt= nltk.FreqDist(POS_big_noPunt) #senza la punteggiatura
    POS_bigrammi=  DIST_bigrammi_noPunt.most_common(10) #prendo solo i primi 10
    POS_bigrammi_freq=  DIST_bigrammi_noPunt.most_common(10) #prendo solo i primi 10
    return POS_bigrammi,  POS_bigrammi_freq



# I 10 TRIGRAMMI DI PoS PIÙ FREQUENTI (con e senza punteggiatura)
def trigrammi(TokenPOS):
#Anche qui  creo due liste (una con e una senza punteggiatura).
    Trig= nltk.trigrams(TokenPOS)
    POS_trig= [] #lista con punteggiatura
    POS_trig_noPunt= [] #lista senza punteggiatura
    for trigram in Trig:
        POS_trig.append((trigram[0][1], trigram[1][1], trigram[2][1]))
        if ((trigram[0][0] not in punteggiatura) and (trigram[1][0] not in punteggiatura) and (trigram[2][0]not in punteggiatura)):
            POS_trig_noPunt.append((trigram[0][1], trigram[1][1], trigram[2][1]))
            
    #prendo le distribuzioni di frequenze di entrambe le liste dei trigrammi di POS con frequenza maggiore.         
    DIST_trigrammi= nltk.FreqDist(POS_trig) #con punteggiatura
    DIST_trigrammi_noPunt= nltk.FreqDist(POS_trig_noPunt) #senza punteggiatura
    POS_trigrammi=  DIST_trigrammi_noPunt.most_common(10) #prendo solo i primi 10
    POS_trigrammi_freq=  DIST_trigrammi_noPunt.most_common(10) #prendo solo i primi 10
    return POS_trigrammi,  POS_trigrammi_freq



# I 20 AGGETTIVI PIÙ FREQUENTI
def Aggettivi(lista):
    #creo la lista per gli aggettivi
    Agg= []

    for token in lista:
       if token[1] in aggettivi: #mi svolge il confronto dei POS-Tag (attraverso la varaibile "aggettivi") mi verifica se il token è uguale ad una delle POS elencate. 
           Agg.append(token[0])
    dist_aggettivi= nltk.FreqDist(Agg) #calcolo la distribuzione delle frequenze degli aggettivi
    Aggettivi_frequenti= dist_aggettivi.most_common(20) #prendo solo i primi 20 aggettivi più frequenti. 
    return Aggettivi_frequenti

# I 20 AVVERBI PIÙ FREQUENTI
def Avverbi(lista):
    #creo una lista per gli avverbi 
    Avv= []
    for token in lista:
       if token[1] in avverbi: #mi svolge il confronto dei POS-Tag (attraverso la varaibile "avverbi") mi verifica se il token è uguale ad una delle POS elencate
           Avv.append(token[0])
    dist_avverbi= nltk.FreqDist(Avv) #calcolo la distribuzione delle frequenze degli avverbi
    Avverbi_frequenti= dist_avverbi.most_common(20) #prendo solo i primi 20 avverbi più frequenti
    return Avverbi_frequenti




# I 15 NOMI PROPRI DI PERSONA PIÙ FREQUENTI (ordinati per frequenza)

def NP(lista_TokenPos):
    albero= nltk.ne_chunk(lista_TokenPos)# lista degli alberi sintattici che contengono il testo. 
    nomi= [] #deve contenere  solamente le NAME  ENTITY PERSON
    for node in albero: #devo scorrere tutto l'albero, nodo per nodo
        str_Nomi= "" # stringa vuota per i nomi trovati
        # devo mettere tutti i nomi di persona trovati, in una stringa vuota 
        if hasattr(node, "label"): 
            if node.label() in ["PERSON"]: #  la NAMED ENTITY deve essere PERSON
                for partNE in node.leaves():
                    str_Nomi= str_Nomi+""+ partNE[0] # metto questa stringa in una lista contenente tutti i nomi propri di persona   trovati nei vari nodi analizzati. 
                    nomi.append(str_Nomi)
    Nome_Dist= nltk.FreqDist(nomi) #estraggo la distribuzione delle frequenze dei nomi propri di persona
    Nome_Dist_n15= Nome_Dist.most_common(15) # devo prendere solamente i primi 15 nomi pù frequenti
    return Nome_Dist_n15


# ORDINARE 20 BIGRAMMI COMPOSTI DA AGGETTIVO e SOSTANTIVO DOVE OGNI TOKEN HA UNA FREQUENZA > 3 
                    
def Bigrams_Agg_Sost(tokensPos, tok):
    big= list(nltk.bigrams(tokensPos))
    FreqBigram= []
    bigram_Agg_Sost= []

    #devo creare una lista dei bigrammi formati da token che sia > di 3
    for bigram in big:
        if((tok.count(bigram[0][0])>3) and (tok.count(bigram [1][0])>3)):
            FreqBigram.append(bigram)
#devo creare una lista formata da bigrammi con una frequenza che sia > di 3, il 1° token deve essere un aggettivo mentre il 2°deve essere un sostantivo. 
    for bigram in FreqBigram:
        if ((bigram[0][1] in aggettivi) and (bigram[1][1] in sostantivi)):
            bigram_Agg_Sost.append(bigram)

    dist_big_Agg_Sost= nltk.FreqDist(bigram_Agg_Sost)
    dist_big_Agg_Sost_20= dist_big_Agg_Sost.most_common(20)# devo estrarre i primi 20 più frequenti 

    D_bigrams_Agg_Sost= list(set(bigram_Agg_Sost))

    prob_CondAS= []
    
# faccio scorrere i bigrammi già filtrati che sono differenti da loro, di ogni bigramma devo calcolare la probabilità condizionata attraverso l'utilizzo della definizione a posteriori. Essa parte dalle frequeze dei bigrammi, devo creare una lista che contenga i bigrammi con la probabilità relativa condizionata.
    for bigram in D_bigrams_Agg_Sost:
        FreqBigrams= big.count(bigram)
        FreqTermine1= tok.count(bigram[0][0])

        ProbCond= FreqBigrams/FreqTermine1
        prob_CondAS.append((bigram, ProbCond))

        
#Attraverso gli elementi della funzione "sorted" ordino la lista attraverso i valori decrescenti della probab. cond.
    Sort_prob_CondAS= sorted(prob_CondAS, reverse= True, key = lambda x:x[1])
    Sort_prob_Cond20= Sort_prob_CondAS[:20] #prendo i primi 20 

    bigramLMI= []
   # devo creare una lista che contenga bigrammi diversi fra loro ed il relativo  valore della LMI, utilizzo sempre la def. a posteriori di probabilità 
    for bigram in D_bigrams_Agg_Sost:
        FreqBigrams= big.count(bigram)
        FreqTermine1= tok.count(bigram [0][0])
        ProbTermine1= FreqTermine1/ len(tok)

    FreqTermine2= tok.count(bigram [1][0])
    ProbTermine2= FreqTermine2/ len(tok)
    ProbCond= FreqBigrams/ FreqTermine1
    ProbCong= ProbCond * ProbTermine1
    P= ProbCong / (ProbTermine1 * ProbTermine2)

    MI = math.log(P,2) #utilizzo funzioni della librerira Math 
    LMI = FreqBigrams * MI
    bigramLMI.append((bigram, LMI))

    #ordino la lista secondo i valori decrescenti della LMI utilizzando la funzione sorted
    Sort_big_LMI= sorted(bigramLMI, reverse= True, key= lambda x: x[1])
    Sort_big_LMI20= Sort_big_LMI[:20] #devo prendere i primi 20

    return dist_big_Agg_Sost_20, Sort_prob_Cond20, Sort_big_LMI20
    

        
def main(file1, file2):
                                               
    # è il tokenizzatore di NLTK
    tokenizzatore= nltk.data.load("nltk:tokenizers/punkt/english.pickle")
    
    #apro il file1 in modalità di sola lettura 
    lettura_testo1= open(file1, mode= "r", encoding="utf-8")

    #apro il file2 in modalità di sola lettura 
    lettura_testo2= open(file2, mode= "r", encoding="utf-8")

    #leggo il file_testo1
    tot1= lettura_testo1.read()

    #leggo il file_testo2
    tot2= lettura_testo2.read()

    #divido i  testi in FRASI
    lista_frase1= tokenizzatore.tokenize(tot1)
    lista_frase2= tokenizzatore.tokenize(tot2)



    Tok1= []
    Tok2= []


    for frase in lista_frase1:
        tokens= nltk.word_tokenize(frase)
        Tok1= Tok1+tokens

    for frase in lista_frase2:
        tokens= nltk.word_tokenize(frase)
        Tok2= Tok2+tokens

    token_pos_txt1= nltk.pos_tag(Tok1)
    token_pos_txt2= nltk.pos_tag(Tok2)


#-----------------------------------------------RICHIAMO LE FUNZIONI--------------------------------------------------------

#-------> NUMERO(1.0) le 10 Pos più frequenti
    Posn10_txt1, Posn10_nopunt_txt1= dieciposfreq(token_pos_txt1)
    Posn10_txt2, Posn10_nopunt_txt2= dieciposfreq(token_pos_txt2)
 

#-------> NUMERO(1.1) i 10 bigrammi di Pos più frequenti
    Pos_big10_txt1, Pos_big10_nopunt_txt1= bigrammi(token_pos_txt1)
    Pos_big10_txt2, Pos_big10_nopunt_txt2= bigrammi(token_pos_txt2)


#-------> NUMERO(1.2) i 10 trigrammi di Pos più frequenti
    Pos_trig10_txt1, Pos_trig10_nopunt_txt1= trigrammi(token_pos_txt1)
    Pos_trig10_txt2, Pos_trig10_nopunt_txt2= trigrammi(token_pos_txt2)

#-------> NUMERO(1.3) i 20 aggettivi ed i 20 avverbi più frequenti
    Aggettivi1= Aggettivi(token_pos_txt1)
    Aggettivi2= Aggettivi(token_pos_txt2)
    
    Avverbi1= Avverbi(token_pos_txt1)
    Avverbi2= Avverbi(token_pos_txt2)

#-------> NUMERO (2.0) i 20 bigrammi  composti da Aggettivo e Sostantivo... con frquenza massima

    BigramsFreq_max1, BigramsProbCond_max1, BigramsLMI_max1 = Bigrams_Agg_Sost(token_pos_txt1, Tok1)
    
    BigramsFreq_max2, BigramsProbCond_max2, BigramsLMI_max2 = Bigrams_Agg_Sost(token_pos_txt2, Tok2)


#-------> NUMERO (2.0) i 20 bigrammi  composti da Aggettivo e Sostantivo...

#-------> NUMERO (2.0) i 20 bigrammi  composti da Aggettivo e Sostantivo...

    
#-------> NUMERO 4 i 15 nomi di persona più frequenti (ordinati per frequenza)
    NP1= NP(token_pos_txt1)
    NP2= NP(token_pos_txt2)
    

       
    
    


#----------------------------------------------FACCIO I PRINT PER IL RISULTATO----------------------------------------------

    print ("Le 10 PoS PIÙ FREQUENTI CON e SENZA PUNTEGGIATURA DEL", file1)
    print("")
    
    print ("  Le 10 PoS più frequenti senza la punteggiatura nel", file1, "sono:",  Posn10_nopunt_txt1)
    print ("")
    
    print ("  Le 10 PoS più frequenti considerando anche la punteggiatura  nel", file1, "sono:",  Posn10_txt1)
    print ("")
    
    print ("Le 10 PoS più frequenti CON e SENZA PUNTEGGIATURA DEL", file2)
    print("")
    
    print ("  Le 10 PoS più frequenti senza la punteggiatura nel", file2, "sono:",  Posn10_nopunt_txt2)
    print ("")
    
    print ("  Le 10 PoS più frequenti considerando anche la punteggiatura  nel", file2, "sono:",  Posn10_txt2)
    print("")
    print("")


    
    print("I 10 BIGRAMMI DI PoS PIÙ FREQUENTI")
    print("")
    
    print("  I 10 bigrammi di PoS più frquenti senza la punteggiatura nel", file1, "sono", Pos_big10_nopunt_txt1)
    print("")
    
    print("  I 10 bigrammi di PoS più frquenti con la punteggiatura nel", file1, "sono",  Pos_big10_txt1 )
    print("")
    
    print("  I 10 bigrammi di PoS più frquenti senza la punteggiatura nel", file2, "sono", Pos_big10_nopunt_txt2)
    print("")
    
    print("  I 10 bigrammi di PoS più frquenti con la punteggiatura nel", file2, "sono",  Pos_big10_txt2)
    print("")
    print("")


    
    print("I 10 TRIGRAMMI DI PoS PIÙ FREQUENTI")
    print("")
    
    print("  I 10 trigrammi di PoS più frquenti senza la punteggiatura nel", file1, "sono", Pos_trig10_nopunt_txt1)
    print("")
    
    print("  I 10 trigrammi di PoS più frquenti con la punteggiatura nel", file1, "sono",  Pos_trig10_txt1 )
    print("")
    
    print("  I 10 trigrammi di PoS più frquenti senza la punteggiatura nel", file2, "sono", Pos_trig10_nopunt_txt2)
    print("")

    print("  I 10 trigrammi di PoS più frquenti con la punteggiatura nel", file2, "sono",  Pos_trig10_txt2)
    print("")
    print("")
    


    print("  I 20 AGGETTIVI ed i 20 AVVERBI PIÙ FREQUENTI")
    print("")
    
    print("  I 20 aggettivi più frequenti  in", file1, "sono", Aggettivi1)
    print("")
    
    print("  I 20 aggettivi più frequenti  in", file2, "sono", Aggettivi2)
    print("")
    print("")
    
    print("  I 20 avverbi più frequenti  in", file1, "sono", Avverbi1)
    print("")
    
    print("  I 20 avverbi più frequenti  in", file2, "sono", Avverbi2)
    print("")



    print(" I 15 NOMI PROPRI DI PERSONA PIÙ FREQUENTI (ordinati per frequenza)")
    print("")

    print("  I 15 Nomi Propri di persona del", file1, "ordinati per frequenza sono:", NP1)
    print(" ")
    
    print("  I 15 Nomi Propri di persona del", file2, "ordinati per frequenza sono:", NP2)
    print("")
    print("")


    
    print("  I 20 bigrammi con:")
    print (" frequenza massima del", file1, "sono", BigramsFreq_max1)
    print("")

    print ("  mentre del", file2, "sono", BigramsFreq_max2)
    print("")
    print("")


    print("  I 20 bigrammi con:")
    print("  probabilità condizionata massima del", file1, "sono", BigramsProbCond_max1)
    print("")
    
    print("  mentre del", file2, "sono", BigramsProbCond_max2)
    print("")
    print("")



    print("  I 20 bigrammi con:")
    print("  forza associativa massima del", file1, "sono", BigramsLMI_max1)
    print("")
    
    print("  mentre del", file2, "sono", BigramsLMI_max2)
        
main(sys.argv[1], sys.argv[2])
