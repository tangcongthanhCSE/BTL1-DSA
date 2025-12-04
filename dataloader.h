/*
 * Click nbfs://nbhost/SystemFileSystem/Templates/Licenses/license-default.txt to change this license
 * Click nbfs://nbhost/SystemFileSystem/Templates/cppFiles/file.h to edit this template
 */

/* 
 * File:   dataloader.h
 * Author: ltsach
 *
 * Created on September 2, 2024, 4:01 PM
 */

#ifndef DATALOADER_H
#define DATALOADER_H
#include "ann/xtensor_lib.h"
#include "ann/dataset.h"

using namespace std;

template<typename DType, typename LType>
class DataLoader{
public:
    class Iterator;
private:
    Dataset<DType, LType>* ptr_dataset;
    int batch_size;
    bool shuffle;
    bool drop_last;
    /*TODO: add more member variables to support the iteration*/
     xt::xarray<unsigned long> arrayShuffle;
public:
    DataLoader(Dataset<DType, LType>* ptr_dataset,
            int batch_size,
            bool shuffle=true,
            bool drop_last=false, int seed = -1): ptr_dataset(ptr_dataset),
        batch_size(batch_size),shuffle(shuffle),drop_last(drop_last)
    {
        /*TODO: Add your code to do the initialization */
      arrayShuffle = xt::arange<unsigned long>(ptr_dataset->len());
   
        if (shuffle) {
          if (seed >= 0){
            xt::random::seed(seed);
            xt::random::shuffle(arrayShuffle);
            } else {
            xt::random::shuffle(arrayShuffle);
            }
        }
    }
    virtual ~DataLoader(){}
    
    /////////////////////////////////////////////////////////////////////////
    // The section for supporting the iteration and for-each to DataLoader //
    /// START: Section                                                     //
    /////////////////////////////////////////////////////////////////////////
    
    /*TODO: Add your code here to support iteration on batch*/
     Iterator begin() {
    // TODO implement
     return Iterator(this, 0);
    }

  Iterator end() {
    // TODO implement
    int num= ptr_dataset->len()/batch_size;
      int moduleCheck= ptr_dataset->len()%batch_size;
      int endpos;

    if(ptr_dataset->len()==0||num==0){//rong
        endpos = 0;
    }
    else if(num<=0&&drop_last==true){// len < bathcsize
        endpos=0;
    }
    else if(num<=0&&drop_last==false){// len < bathcsize
        endpos=1;
    }
    else{  // TH con lai
        if(!(drop_last)){//droplast = false -> tach
              if(moduleCheck==0){
                endpos= num;
              }
              else{
                endpos=num;
              }
        }
        else{//droplast = true -> ko tach
            endpos=num;
        }


    }            
    return Iterator(this, endpos);
  }

  // TODO implement forech
  class Iterator {
    private:
    
    DataLoader* ptr_dataloader;
    int position;
   public:
   
    Iterator(DataLoader* ptr_dataloader, int position) : ptr_dataloader(ptr_dataloader), position(position) {}

    Iterator& operator=(const Iterator& iterator) {
    

      if (this != &iterator) {
        ptr_dataloader = iterator.ptr_dataloader;
        position = iterator.position;
      }
      return *this;
    }

    Iterator& operator++() {
      
      ++position;  
      return *this;
    }

    Iterator operator++(int) {
   
      Iterator temp = *this;
      ++position;
      return temp;
    }

    bool operator!=(const Iterator& other) const {
      
      return position != other.position;
    }

    Batch<DType, LType> operator*() const {
      
        int num= ptr_dataloader->ptr_dataset->len()/(ptr_dataloader->batch_size);
      int moduleCheck= ptr_dataloader->ptr_dataset->len()%(ptr_dataloader->batch_size);
      int start,end;
       bool legit=true;

      if(num!=0){
        legit=true;
      }
      else{
        legit=false;
      }
      bool hasDropLast=true;
      if(ptr_dataloader->ptr_dataset->len()==0){
        start=0;
        end=0;
      }
      else if(num<=0){// TH len() < batchsize
          start=0;
          end=ptr_dataloader->ptr_dataset->len();
      }
      else{ // TH con lai
           if(!(ptr_dataloader->drop_last)){ // droplast = false
              hasDropLast=false;
              if(position<num-1){
                start = position*ptr_dataloader->batch_size;
                end = start + ptr_dataloader->batch_size;
              }
              else{
                start = position*ptr_dataloader->batch_size;
                end = ptr_dataloader->ptr_dataset->len(); 
              }
              
              if(moduleCheck!=0){
                if(end>=ptr_dataloader->ptr_dataset->len()){
                  end = ptr_dataloader->ptr_dataset->len();
                }
              }
           }
           else{// droplast = true
           hasDropLast=true;
              start = position*ptr_dataloader->batch_size;
              end = start + ptr_dataloader->batch_size;
           }
      }
      
    // lay shape tu dataset
    xt::svector<unsigned long> data_shape = ptr_dataloader->ptr_dataset->get_data_shape();
    xt::svector<unsigned long> label_shape = ptr_dataloader->ptr_dataset->get_label_shape();
    //sao chep shape
    xt::svector<unsigned long> batch_data_shape(data_shape.begin(),data_shape.end());
    xt::svector<unsigned long> batch_label_shape(label_shape.begin(),label_shape.end());
    batch_data_shape[0] = end - start;
    batch_label_shape[0] = end - start;
    xt::xarray<DType>data_batch = xt::xarray<DType>(batch_data_shape);
    xt::xarray<LType> label_batch= xt::xarray<LType>(batch_label_shape);
    
    bool hasShuffle=false;
    // Ép kiểu để truy cập vào dữ liệu từ dataset
    TensorDataset<DType, LType>* tensor_dataset = dynamic_cast<TensorDataset<DType, LType>*>(ptr_dataloader->ptr_dataset);
        for (int i = start; i < end; ++i) {
          
          if(ptr_dataloader->shuffle){//co shuffle
            hasShuffle=true;
            auto data_label = tensor_dataset->getitem(ptr_dataloader->arrayShuffle(i));
            if(data_shape.size()!=0){
                xt::view(data_batch, i - start) = data_label.getData();
            }
             
            if (label_shape.size() != 0) {
                xt::view(label_batch, i - start) = data_label.getLabel();
            }
            else{
              label_batch=data_label.getLabel();
            }
          }
          else{// khong shuffle
            hasShuffle=false;
            auto data_label = tensor_dataset->getitem(i);
            if(data_shape.size()!=0){
                xt::view(data_batch, i - start) = data_label.getData();
            }            
            if (label_shape.size() != 0) {
                xt::view(label_batch, i - start) = data_label.getLabel();
            }
            else{
              label_batch=data_label.getLabel();
            }
          }  
    }

    return Batch<DType, LType>(data_batch, label_batch);
    }
 
  };
    /////////////////////////////////////////////////////////////////////////
    // The section for supporting the iteration and for-each to DataLoader //
    /// END: Section                                                       //
    /////////////////////////////////////////////////////////////////////////
   
};


#endif /* DATALOADER_H */

