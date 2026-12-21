
    
import sys
import nltk
import codecs


#ESCLUDO LA PUNTEGGIATURA
punteggiatura= [".", ":","!","?",",",";","(",")","[","]"]

#CALCOLO IL NUMERO DI FRASI
def n_Frasi(frasi):
    tot_F=len(frasi)
    return tot_F

#CALCOLO IL NUMERO DI TOKEN
def n_Token(frasi):
    tokensTOT = []
    
    for frase in frasi:
        tokens = nltk.word_tokenize(frase)
        tokensTOT += tokens
    return len(tokensTOT)


#CALCOLO LA LUNGHEZZA MEDIA DELLE FRASI E DEI TOKEN

def Lung_Media(frasi, tokens):
    #inizializzo a 0.0 alcune variabili
    n_frasi= 0.0
    n_token= 0.0
    l_MediaFrasi= 0.0
    l_MediaToken= 0.0
    n_caratteri= 0.0
    # faccio scorrere le Frasi ed i Token e aggiorno i contatori(n_frasi ed n_token)
    for frase in frasi:
        n_frasi= n_frasi+1
    for token in tokens:
        n_token= n_token+1
        #calcolo la lunghezza media delle frasi
        l_MediaFrasi= n_token/n_frasi
        n_Tot_Token= n_token
        
    for token in tokens:
        # bisogna fare una lista di elementi di punteggiatura
        # se l'elemento che sto contando non fa parte della lista allora va bene e lo posso contare
        if token not in punteggiatura:
            n_caratteri= len(token)+ n_caratteri
        else:
        #se l'elemento che sto contando fa parte della lista degli elementi di punteggiatura allora lo devo togliere facendo -1
            n_token= n_token - 1
            #calcolo la lunghezza media dei Token
    l_MediaToken= n_caratteri/n_token
    return l_MediaToken, l_MediaFrasi
        
    
#CALCOLO HAPAX SUI PRIMI 1000 TOKEN
def n_hapax(tok):
    count_hapax= 0 # conto gli hapax
    conta=0 # conta i token 
    vocabolario= set(tok)

    #per ogni token che è presente nel vocabolario 
    for token in vocabolario:
        conta= conta+1
        freq_tokens= tok.count(token)
        if conta <= 1000: #deve essere < di 1000, se superiore non esegue
            if freq_tokens == 1: #se la frequenza è 1 aggiungo il token agli hapax 
               count_hapax +=1
    return count_hapax

#CALCOLO LA GRANDEZZA DEL VOCABOLARIO E LA Type Token Ratio(TTR) ALL'AUMENTARE DEL CORPUS DI 500 TOKENS

print ("--- PROGRAMMA NUMERO 1 ---")
print("")
print(" TESTO NUMERO 1 ")
print ("")
def vocabolarioTTR(tokens):
    lung_Testo= len(tokens) 
    #devo scorrere tutto il testo, prendo parti sempre più grandi del testo,
    #di queste parti poi ci devo calcolare il VOC e la TTR.
   # In fine stampo per poter passare ad un'altra parte del testo fino a quando non termina.
    for i in range(0, len(tokens), 500):
        Token500 = tokens[0:i+500] #mi fa crescere il vocabolario ogni volta di 500
        Voc_500= list(set(Token500))
        lunghezzaVocabolario500= len(Voc_500) # calcolo la lunghezza
        TTR500= lunghezzaVocabolario500 / len(Token500)

        #printo i vari risultati
        print("")
        print("  LUNGHEZZA DEL VOCABOLARIO E TTR ")
        print("")
        print ("  Incremento di cinquecento", i, "-", i+500)
        print("  Grandezza voc", lunghezzaVocabolario500)
        print("  TTR", TTR500)
        print("")
        
#CALCOLO LA DISTRIBUZIONE IN TERMINI DI PERCENTUALE DELLE PAROLE PIENE E DELLE PAROLE FUNZIONALI

def distribuzione(parole):
    #inizializzo tutte le variabili a 0.0
    tokPoSTOTALI=[]
    Aggettivi=0.0
    Sostantivi=0.0
    Verbi=0.0
    Avverbi=0.0
    Articoli=0.0
    Preposizioni=0.0
    Congiunzioni=0.0
    Pronomi=0.0
    Num_Tokens=0.0
    for token in parole:
        #devo utilizzare il pos_tag che mi esegue l'analisi a tutti i token
        tokens=nltk.word_tokenize(token)
        TokeninPos= nltk.pos_tag(tokens)
        tokPoSTOTALI+= TokeninPos
        Num_Tokens += len(tokens)
    for token in tokPoSTOTALI:
        if token[1] in["JJ", "JJR", "JJS"]: #se è un AGGETTIVO  aumento di 1 
            Aggettivi+=1
        if token[1] in["NN","NNS","NNP", "NNPS"]:#se è un SOSTANTIVO  aumento di 1
            Sostantivi+=1
        if token[1] in["VB", "VBD","VBG","VBN","VBP","VBZ"]: #se è un VERBO aumento di 1
            Verbi+=1
        if token[1] in["RB", "RBR", "RBS"]: #se è un AVVERBIO aumento di 1
            Avverbi+=1
        if token[1] in["DT"]: #se è un ARTICOLO aumento di 1
            Articoli+=1
        if token[1] in["IN"]: #se è una PREPOSIZIONE  aumento di 1
            Preposizioni+=1
        if token[1] in["CC", "IN"]: #se è una CONGIUNZIONE aumento di 1
            Congiunzioni+=1
        if token[1] in["WP","WP$"]: #se è un PRONOME aumento di 1
            Pronomi+=1
    PercentageAgg= float(Aggettivi/Num_Tokens)*100
    PercentageSost= float(Sostantivi/Num_Tokens)*100
    PercentageV= float(Verbi/Num_Tokens)*100
    PercentageAvv= float(Avverbi/Num_Tokens)*100
    PercentageArt= float(Articoli/Num_Tokens)*100
    PercentagePrep= float(Preposizioni/Num_Tokens)*100
    PercentageCong= float(Congiunzioni/Num_Tokens)*100
    PercentagePron= float(Pronomi/Num_Tokens)*100
    
    return PercentageAgg, PercentageSost, PercentageV, PercentageAvv, PercentageArt,PercentagePrep, PercentageCong, PercentagePron
    
    


    
def main (file1, file2):
    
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
    
    #lunghezza dei testi in FRASI
    lista_frase1= tokenizzatore.tokenize(tot1)
    lista_frase2= tokenizzatore.tokenize(tot2)

    Tokens1= []
    Tokens2= []

    for frase in lista_frase1:
        tokens= nltk.word_tokenize(frase)
        Tokens1= Tokens1+tokens

    for frase in lista_frase2:
        tokens= nltk.word_tokenize(frase)
        Tokens2= Tokens2+tokens


    

#-----------------------------------------------RICHIAMO LE FUNZIONI--------------------------------------------------------

    #CALCOLO IL NUMERO DI FRASI
    lunghezza_frase1= n_Frasi(lista_frase1)
    lunghezza_frase2= n_Frasi(lista_frase2)

    #CALCOLO IL NUMERO DI TOKEN
    lunghezza_token1= n_Token(Tokens1)
    lunghezza_token2= n_Token(Tokens2)

    #CALCOLO LUNGHEZZA MEDIA DELLE FRASI IN TERMINI DI TOKEN  E TOKENS (NO PUNT.) IN TERMINI DI CARATTERE
    l_MediaFrasi1, l_Media_Token1= Lung_Media(lista_frase1, Tokens1)
    l_MediaFrasi2, l_Media_Token2= Lung_Media(lista_frase2, Tokens2)

    #CALCOLO HAPAX SUI PRIMI 1000 TOKEN
    calcolo_hapax1= n_hapax(Tokens1)
    calcolo_hapax2= n_hapax(Tokens2)

    #CALCOLO LA GRANDEZZA DEL VOCABOLARIO E LA RICCHEZZA LESSICALE ATTRAVERSO LA (TTR) ALL'AUMENTARE DEL CORPUS DI 500 TOKEN
  
    vocabolarioTTR(Tokens1)
    print("")
    print("")
    print("TESTO NUMERO 2")
    print("")
    print("")
    vocabolarioTTR(Tokens2)
    
    #PERCENTUALE PAROLE PIENE E FUNZIONALI
    PercentageAgg1, PercentageSost1, PercentageV1, PercentageAvv1, PercentageArt1, PercentagePrep1, PercentageCong1, PercentagePron1=distribuzione(Tokens1)
    PercentageAgg2, PercentageSost2, PercentageV2, PercentageAvv2, PercentageArt2, PercentagePrep2, PercentageCong2, PercentagePron2=distribuzione(Tokens2)
  
    
    

#----------------------------------------------FACCIO I PRINT PER IL RISULTATO-----------------------------------------------

  
    
#------->  NUMERO 1 (FRASI)
    print ("  NUMERO DELLE FRASI  ")
    print ("  Il numero di FRASI nel", file1, "sono", lunghezza_frase1)
    print ("  Il numero di FRASI nel", file2, "sono", lunghezza_frase2)
    print ("")
    
#------->  NUMERO 1 (TOKEN)
    print ("  NUMERO DEI TOKEN  ")
    print ("  Il numero dei TOKEN  nel", file1, "sono", lunghezza_token1)
    print ("  Il numero dei TOKEN  nel", file2, "sono", lunghezza_token2)
    print ("")


#------->  NUMERO 2 LUNG.MEDIA (FRASI e TOKEN)

    print ("  LUNGHEZZA MEDIA DELLE FRASI IN TERMINI DI TOKEN E DEI TOKEN IN TERMINI DI CARATTERE ")
    print   ("  La lunghezza Media delle FRASI e dei TOKEN del", file1,"è di:", l_MediaFrasi1,"e", l_Media_Token1)
    print   ("  La lunghezza Media delle FRASI e dei TOKEN del", file1,"è di:", l_MediaFrasi2,"e", l_Media_Token2)
    print ("")
    

#------->  NUMERO 3 IL NUMERO DI HAPAX SUI PRIMI 1000 TOKEN

    print ("  Il NUMERO DI HAPAX SUI PRIMI MILLE TOKEN ")
    print ("  Il numero di Hapax sui primi 1000 token del", file1,"è di:", calcolo_hapax1)
    print ("  Il numero di Hapax sui primi 1000 token del", file2,"è di:", calcolo_hapax2)
    print ("")

#------->  CALCOLO LA GRAND. DEL VOC. E LA RICCH. LESSICALE ATTRAVERSO LA (TTR) ALL'AUMENTARE DEL CORPUS DI 500 TOKEN

# Ho eseguito il print FUORI dalla funzione MAIN

#-------> CALCOLO LA PERCENTUALE DELLE PAROLE PIENE E DELLE PAROLE FUNZIONALI
    print("   LA PERCENTUALE DELLE PAROLE PIENE E DELLE PAROLE FUNZIONALI")
    print("")
    print ("  PAROLE PIENE", file1)
    print("  1 --> La distribuzione in percentuale degli AGGETTIVI in ", file1, "è di", PercentageAgg1, "%")
    print("")
    print("  2 --> La distribuzione in percentuale dei SOSTANTIVI in ", file1, "è di", PercentageSost1, "% ")
    print("")
    print("  3 --> La distribuzione in percentuale dei VERBI in ", file1, "è di", PercentageV1, "% ")
    print("")
    print("  4 --> La distribuzione in percentuale degli AVVERBI in ", file1, "è di", PercentageAvv1, "% ")
    print("")
    
    print("  PAROLE FUNZIONALI", file1)
    print("  5 --> La distribuzione in percentuale degli ARTICOLI in ", file1, "è di", PercentageArt1, "%")
    print("")
    print("  6 --> La distribuzione in percentuale delle CONGIUNZIONI in ", file1, "è di", PercentageCong1, "%")
    print("")
    print("  7 --> La distribuzione in percentuale delle PREPOSIZIONI in ", file1, "è di", PercentagePrep1, "%")
    print("")
    print("  8 --> La distribuzione in percentuale dei PRONOMI in ", file1, "è di", PercentagePron1, "%")
    print("")
    
    print("  PAROLE PIENE", file2)
    print("  1 --> La distribuzione in percentuale degli AGGETTIVI in ", file2, "è di",PercentageAgg2, "%")
    print(" ")
    print("  2 --> La distribuzione in percentuale dei SOSTANTIVI in ", file2, "è di", PercentageSost2, "%")
    print(" ")
    print("  3 --> La distribuzione in percentuale dei VERBI in ", file2, "è di", PercentageV2, "%")
    print(" ")
    print("  4 --> La distribuzione in percentuale degli AVVERBI in ", file2, "è di", PercentageAvv2, "%")
    print(" ")
    
    print(" PAROLE FUNZIONALI", file2)
    print("  5 --> La distribuzione in percentuale degli ARTICOLI in ", file2, "è di", PercentageArt2, "%")
    print(" ")
    print("  6 --> La distribuzione in percentuale degli CONGIUNZIONI in ", file2, "è di", PercentagePrep2, "%")
    print(" ")
    print("  7 --> La distribuzione in percentuale delle PREPOSIZIONI in ", file2, "è di", PercentageCong2, "%")
    print(" ")
    print("  8 --> La distribuzione in percentuale dei PRONOMI in ", file2, "è di", PercentagePron2, "%")
    print(" ")
    
   
    
main (sys.argv[1], sys.argv[2])
